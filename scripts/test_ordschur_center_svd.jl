#!/usr/bin/env julia
"""
Experiment: ordschur-to-top + single SVD at center for T₂₂ resolvent bound.

For eigenvalues j = 21..50 at K=256, compare two approaches:

  Current (Phase 1b):  no ordschur, natural block split T₁₁ (j-1)×(j-1) | T₂₂ (n-j+1)×(n-j+1),
                        T₁₁ bound via BigFloat SVD+Weyl, T₂₂ via CertifScripts circle scan.

  Proposed:            ordschur to move λ_j to position 1,
                        T₁₁ = 1×1  →  R_T₁₁ = 1/r (trivial, no SVD)
                        T₂₂ = (n-1)×(n-1)  →  single SVD at center z₀=λ_j + Weyl
                        T₁₂ = 1×(n-1) row  →  just norm bound

This is a FEASIBILITY experiment in Float64 (not rigorous). The certified
Schur bridge uses the norm bounds from compute_schur_and_error which are
stored separately; here we approximate ‖Z‖≈‖Z⁻¹‖≈1 and note the main
factor is α = ε_K · ‖Z‖ · R_T · ‖Z⁻¹‖.

Usage:
  julia --project --startup-file=no scripts/test_ordschur_center_svd.jl
"""

using GKWExperiments, BallArithmetic, ArbNumerics
using LinearAlgebra, Printf, Dates, Serialization

const K          = 256
const PRECISION  = 512
const NUM_EIGS   = 50
const N_EIGS_LOW = 20
const N_SPLITTING = 5000

setprecision(ArbFloat, PRECISION)
setprecision(BigFloat, PRECISION)

const DATA_DIR = joinpath(@__DIR__, "..", "data")
const _arb_to_float64_upper = GKWExperiments.NewtonKantorovichCertification._arb_to_float64_upper

println("="^80)
println("EXPERIMENT: ordschur-to-top + center SVD for T₂₂  (K=$K)")
println("="^80)
println("Started: ", now())
println()

# ============================================================================
# Load Schur decomposition
# ============================================================================

cache_p512 = joinpath(DATA_DIR, "bigfloat_schur_K256_P512.jls")
cache_std  = joinpath(DATA_DIR, "bigfloat_schur_K256.jls")

Q_bf = nothing
T_bf = nothing

if isfile(cache_p512)
    @info "Loading BigFloat Schur from $cache_p512..."
    d = Serialization.deserialize(cache_p512)
    Q_bf = d[:Q_bf]
    T_bf = d[:T_bf]
elseif isfile(cache_std)
    @info "Loading BigFloat Schur from $cache_std..."
    d = Serialization.deserialize(cache_std)
    Q_bf = Complex{BigFloat}.(d[1].Z)
    T_bf = Complex{BigFloat}.(d[1].T)
else
    @info "No cache found — building K=$K matrix and Schur (slow)..."
    t0 = time()
    s_arb = ArbComplex(1.0, 0.0)
    M_arb = gkw_matrix_direct(s_arb; K=K)
    A_center = real.(BallArithmetic.mid(arb_to_ball_matrix(M_arb)))
    @printf("  Matrix built in %.1fs\n", time()-t0)
    t0 = time()
    F = schur(Complex{BigFloat}.(A_center))
    Q_bf = Complex{BigFloat}.(F.Z)
    T_bf = Complex{BigFloat}.(F.T)
    @printf("  GenericSchur done in %.1fs\n", time()-t0)
end

n = size(T_bf, 1)
@info "Matrix size: $n × $n"

# Convert to Float64 for fast ordschur and SVD
Q_f64 = Matrix{ComplexF64}(Q_bf)
T_f64 = Matrix{ComplexF64}(T_bf)

T_diag_bf = diag(T_bf)
T_diag_f64 = diag(T_f64)
sorted_idx = sortperm(abs.(T_diag_f64), rev=true)

# Schur bridge norms (approximate; in rigorous code use compute_schur_and_error)
# Q from GenericSchur is nearly unitary. Estimate ‖Q‖ and ‖Q⁻¹‖=‖Q'‖ ≈ 1.
orth_defect = opnorm(Q_f64' * Q_f64 - I)
norm_Z_approx = sqrt(1.0 + orth_defect)          # ‖Q‖₂ ≤ √(1 + δ)
norm_Z_inv_approx = 1.0 / sqrt(1.0 - orth_defect) # ‖Q⁻¹‖₂ ≤ 1/√(1-δ)
@printf("  Orthogonality defect ‖Q'Q-I‖₂ = %.4e\n", orth_defect)
@printf("  ‖Z‖ ≈ %.6f,   ‖Z⁻¹‖ ≈ %.6f  (approximate)\n", norm_Z_approx, norm_Z_inv_approx)

eps_K = _arb_to_float64_upper(compute_Δ(K; N=N_SPLITTING))
@printf("  ε_{K=%d} ≤ %.4e\n", K, eps_K)
println()

# ============================================================================
# Proposed approach: ordschur to position 1 + center SVD for T₂₂
# ============================================================================

println("="^80)
println("PROPOSED: 1×1 T₁₁ + center SVD for T₂₂  (eigenvalues $(N_EIGS_LOW+1)–$NUM_EIGS)")
println("="^80)
println()

# Build a Schur object for use with LinearAlgebra.ordschur
F_schur = Schur(T_f64, Q_f64, T_diag_f64)

@printf("  %3s  %+20s  %10s  %10s  %10s  %10s  %10s  %10s  %6s\n",
        "j", "λ_j", "r", "σ_min(T₂₂)", "R_T₁₁", "R_T₂₂", "‖T₁₂‖", "α", "cert")
println("-"^115)

results_proposed = Dict{Int, NamedTuple}()

for j in (N_EIGS_LOW+1):NUM_EIGS
    t1 = time()

    p = sorted_idx[j]
    λ_j = T_diag_f64[p]

    # Gap to nearest eigenvalue (determines circle radius)
    min_gap = minimum(abs(T_diag_f64[i] - λ_j) for i in 1:n if i != p)
    r = min_gap / 2.0

    # ordschur: move eigenvalue at position p to position 1 (top-left)
    sel = falses(n)
    sel[p] = true
    F_ord = ordschur(F_schur, sel)
    T_ord = F_ord.T   # now T_ord[1,1] ≈ λ_j

    # Extract 1×1 T₁₁, 1×(n-1) T₁₂, (n-1)×(n-1) T₂₂
    T11 = T_ord[1, 1]
    T12 = T_ord[1, 2:n]       # row vector
    T22 = T_ord[2:n, 2:n]

    # T₁₁ resolvent: trivially 1/r on the circle
    R_T11 = 1.0 / r

    # T₁₂ norm (row → spectral norm = L2 norm)
    T12_norm = norm(T12)

    # T₂₂ resolvent via single SVD at center z₀ = T₁₁ ≈ λ_j
    # σ_min(z₀I - T₂₂) computed once; Weyl gives σ_min on full circle ≥ σ_min - r
    sv_T22 = svdvals(T22 - T11 * I)
    sigma_min_center = sv_T22[end]   # smallest singular value at center
    sigma_min_circle = sigma_min_center - r

    if sigma_min_circle <= 0.0
        R_T22  = Inf
        R_T    = Inf
        R_A    = Inf
        alpha  = Inf
        status = "WEYL"
    else
        R_T22 = 1.0 / sigma_min_circle

        # Block resolvent formula: R_T ≤ R_T₁₁·(1 + ‖T₁₂‖·R_T₂₂) + R_T₂₂
        R_T = R_T11 * (1.0 + T12_norm * R_T22) + R_T22

        # Schur bridge: R_A ≤ ‖Z‖ · R_T · ‖Z⁻¹‖
        R_A = norm_Z_approx * R_T * norm_Z_inv_approx

        # Small-gain condition
        alpha  = eps_K * R_A
        status = alpha < 1.0 ? "OK" : "FAIL"
    end

    results_proposed[j] = (r=r, sigma_min=sigma_min_center, alpha=alpha,
                            R_T11=R_T11, R_T22=R_T22, T12_norm=T12_norm,
                            certified=(alpha < 1.0))

    @printf("  %3d  %+20.12e  %10.3e  %10.3e  %10.3e  %10.3e  %10.3e  %10.3e  %6s\n",
            j, real(λ_j), r, sigma_min_center, R_T11, R_T22, T12_norm, alpha, status)
    flush(stdout)
end

println("-"^115)
n_cert = count(v -> v.certified, values(results_proposed))
println()
@printf("  Proposed certified: %d / %d\n", n_cert, NUM_EIGS - N_EIGS_LOW)
println()

# ============================================================================
# Current approach (Phase 1b natural split) — no ordschur, for comparison
# ============================================================================

println("="^80)
println("CURRENT (natural split, no ordschur): eigenvalues $(N_EIGS_LOW+1)–$NUM_EIGS")
println("="^80)
println()
@printf("  %3s  %+20s  %10s  %10s  %10s  %10s  %10s  %10s  %6s\n",
        "j", "λ_j", "r", "σ_min(T₁₁)", "R_T₁₁", "R_T₂₂(scan)", "‖T₁₂‖_F", "α(est)", "cert?")
println("-"^115)

results_current = Dict{Int, NamedTuple}()

for j in (N_EIGS_LOW+1):NUM_EIGS
    p = sorted_idx[j]
    λ_j = T_diag_f64[p]

    k_block = p - 1              # T₁₁ size
    T11_cur = T_f64[1:k_block, 1:k_block]
    T12_cur = T_f64[1:k_block, p:end]
    T22_cur = T_f64[p:end, p:end]

    min_gap = minimum(abs(T_diag_f64[i] - λ_j) for i in 1:n if i != p)
    r = min_gap / 2.0

    # T₁₁: σ_min(z₀I - T₁₁) at center z₀ = λ_j
    sv_T11 = k_block > 0 ? svdvals(T11_cur - λ_j * I) : [Inf]
    sigma_min_T11_center = sv_T11[end]
    sigma_min_T11_circle = sigma_min_T11_center - r

    if sigma_min_T11_circle <= 0.0
        alpha_cur = Inf
        status = "T11fail"
        results_current[j] = (r=r, alpha=Inf, certified=false)
        @printf("  %3d  %+20.12e  %10.3e  %10.3e  %s\n",
                j, real(λ_j), r, sigma_min_T11_center, status)
        continue
    end

    R_T11_cur = 1.0 / sigma_min_T11_circle

    # T₁₂ Frobenius norm (as used in current code)
    T12_norm_cur = norm(T12_cur)   # Frobenius = opnorm for tall/wide

    # T₂₂ contains λ_j at (1,1): circle centred at λ_j, so the resolvent of T₂₂
    # is bounded by CertifScripts scan. Approximate here by gap to nearest T₂₂ eig:
    T22_diag = diag(T22_cur)
    min_T22_gap = minimum(abs(T22_diag[i] - λ_j) for i in 2:length(T22_diag); init=r)
    # worst case: T₂₂[1,1] = λ_j → contribution 1/r; remaining → 1/gap
    R_T22_cur_est = max(1.0/r, 1.0/min_T22_gap)   # rough estimate

    R_T_cur = R_T11_cur * (1.0 + T12_norm_cur * R_T22_cur_est) + R_T22_cur_est
    R_A_cur = norm_Z_approx * R_T_cur * norm_Z_inv_approx
    alpha_cur = eps_K * R_A_cur
    status = alpha_cur < 1.0 ? "OK" : "FAIL"

    results_current[j] = (r=r, alpha=alpha_cur, certified=(alpha_cur < 1.0))

    @printf("  %3d  %+20.12e  %10.3e  %10.3e  %10.3e  %10.3e  %10.3e  %10.3e  %6s\n",
            j, real(λ_j), r, sigma_min_T11_center, R_T11_cur, R_T22_cur_est,
            T12_norm_cur, alpha_cur, status)
    flush(stdout)
end

println("-"^115)
n_cert_cur = count(v -> v.certified, values(results_current))
@printf("  Current (estimated) certified: %d / %d\n", n_cert_cur, NUM_EIGS - N_EIGS_LOW)
println()

# ============================================================================
# Comparison summary
# ============================================================================

println("="^80)
println("COMPARISON SUMMARY")
println("="^80)
println()
@printf("  %3s  %12s  %12s  %8s  %8s\n", "j", "α_proposed", "α_current", "prop?", "cur?")
println("-"^55)

for j in (N_EIGS_LOW+1):NUM_EIGS
    rp = results_proposed[j]
    rc = results_current[j]
    @printf("  %3d  %12.4e  %12.4e  %8s  %8s\n",
            j, rp.alpha, rc.alpha,
            rp.certified ? "OK" : "FAIL",
            rc.certified ? "OK" : "FAIL")
end
println("-"^55)
println()

n_prop = count(v -> v.certified, values(results_proposed))
n_cur  = count(v -> v.certified, values(results_current))
@printf("  Proposed certified:          %d / %d\n", n_prop, NUM_EIGS - N_EIGS_LOW)
@printf("  Current (est.) certified:    %d / %d\n", n_cur,  NUM_EIGS - N_EIGS_LOW)
println()

# Key diagnostic: for proposed approach, show breakdown of dominant terms
println("Key diagnostics for proposed approach:")
println("-"^80)
@printf("  %3s  %10s  %10s  %10s  %10s  %10s\n",
        "j", "r", "σ_min(T₂₂)", "R_T₁₁=1/r", "R_T₂₂", "R_T₁₁·‖T₁₂‖·R_T₂₂")
println("-"^80)
for j in sort(collect(keys(results_proposed)))
    rp = results_proposed[j]
    p = sorted_idx[j]
    λ_j = T_diag_f64[p]
    sel = falses(n); sel[p] = true
    F_ord = ordschur(F_schur, sel)
    T_ord = F_ord.T
    T12 = T_ord[1, 2:n]
    T12_norm = norm(T12)
    cross_term = (1.0/rp.r) * T12_norm * (isinf(rp.R_T22) ? Inf : rp.R_T22)
    @printf("  %3d  %10.3e  %10.3e  %10.3e  %10.3e  %10.3e\n",
            j, rp.r, rp.sigma_min, 1.0/rp.r, rp.R_T22, cross_term)
end
println()
println("Done: ", now())
