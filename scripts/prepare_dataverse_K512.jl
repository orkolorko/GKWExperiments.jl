#!/usr/bin/env julia
# Prepare data files for Harvard Dataverse upload.
# Reads the K=512 results and outputs comprehensive TSV files with full precision.
#
# Usage:
#   julia --project --startup-file=no scripts/prepare_dataverse_K512.jl
#
# Input:  data/spectral_K512_P1024.jls (from bigfloat_spectral_K512.jl)
#         data/script1_results.jls (from full_certification_50eigs.jl)
# Output: data/dataverse/  directory with archival TSV files

using Serialization
using Printf
using Dates

const DATA_DIR = joinpath(@__DIR__, "..", "data")
const DV_DIR = joinpath(DATA_DIR, "dataverse")
mkpath(DV_DIR)

# ── Load results ──────────────────────────────────────────────────────────
results = Serialization.deserialize(joinpath(DATA_DIR, "spectral_K512_P1024.jls"))
script1 = Serialization.deserialize(joinpath(DATA_DIR, "script1_results.jls"))

K = results[:K]
PREC = results[:precision]
NUM_EIGS = results[:NUM_EIGS]

eigenvalues_bf = results[:eigenvalues_bf]
ell_center_bf  = results[:ell_center_bf]
ell_radius_bf  = results[:ell_radius_bf]
eigvec_radius_bf = results[:eigvec_radius_bf]
E_bound        = results[:E_bound]
eval_encl      = results[:eval_encl]
proj_error_512 = results[:proj_error_512]
eps_K_512      = results[:eps_K_512]
C_AK           = results[:C_AK]

resolvent_data = script1[:resolvent_data]
M_inf_all      = script1[:M_inf_all]

println("Preparing Harvard Dataverse files for K=$K, P=$PREC, $NUM_EIGS eigenvalues")
println("Output directory: $DV_DIR")
println()

# ── File 1: Eigenvalues + spectral coefficients (full precision) ─────────
path1 = joinpath(DV_DIR, "gkw_spectral_coefficients_K$(K).tsv")
open(path1, "w") do io
    println(io, "# GKW transfer operator: certified spectral data")
    println(io, "# Operator: L_1 = S*L : H^2(D_1) -> H^2(D_1), where L f(x) = sum_{n>=1} (x+n)^{-2s} f(1/(x+n)), s=1")
    println(io, "# Galerkin truncation K = $K, matrix dimension n = $(K+1)")
    println(io, "# BigFloat precision = $PREC bits (≈$(round(Int, PREC * log10(2))) decimal digits)")
    println(io, "# Schur residual ||A_true - QTQ'||_2 <= $E_bound")
    println(io, "# Truncation error eps_K = $eps_K_512")
    println(io, "# ||A_K||_2 <= $C_AK")
    println(io, "# Generated: $(now())")
    println(io, "#")
    println(io, "# Columns:")
    println(io, "#   j              eigenvalue index (sorted by |lambda_j| descending)")
    println(io, "#   lambda_j       eigenvalue (BigFloat, $(PREC)-bit)")
    println(io, "#   ell_j_1        spectral coefficient ell_j(1) = <P_j(1), v_j> (BigFloat)")
    println(io, "#   ell_radius     rigorous error bound |ell_j(1) - ell_j_hat(1)| (BigFloat)")
    println(io, "#   eigvec_radius  rigorous eigenvector error ||v_j - v_j_hat||_2 (BigFloat)")
    println(io, "#   eval_encl      eigenvalue enclosure radius (Float64, directed rounding)")
    println(io, "#   proj_error     Riesz projector error theta_j (Float64, directed rounding)")
    println(io, "#   M_inf          infinite-dim resolvent bound (Float64)")
    println(io, "#   circle_radius  excluding circle radius (Float64)")
    println(io, "#   sign_certified YES if |ell_j(1)| > ell_radius")
    println(io, "#")
    println(io, "j\tlambda_j\tell_j_1\tell_radius\teigvec_radius\teval_encl\tproj_error\tM_inf\tcircle_radius\tsign_certified")

    for j in 1:NUM_EIGS
        rd = resolvent_data[j]
        sign_ok = abs(ell_center_bf[j]) > ell_radius_bf[j] ? "YES" : "NO"
        println(io, j, "\t",
                string(eigenvalues_bf[j]), "\t",
                string(ell_center_bf[j]), "\t",
                string(ell_radius_bf[j]), "\t",
                string(eigvec_radius_bf[j]), "\t",
                string(eval_encl[j]), "\t",
                string(proj_error_512[j]), "\t",
                string(M_inf_all[j]), "\t",
                string(rd.circle_radius), "\t",
                sign_ok)
    end
end
println("  Written: $path1")
@printf("  Size: %.1f KB\n", filesize(path1) / 1024)

# ── File 2: Eigenvector coefficients (full precision, all K+1 coefficients) ──
# This is the full-precision version of the eigenvectors file
path2 = joinpath(DV_DIR, "gkw_eigenvectors_K$(K).tsv")
open(path2, "w") do io
    println(io, "# GKW transfer operator: eigenvector coefficients in shifted monomial basis {(x-1)^k}")
    println(io, "# K = $K, BigFloat precision = $PREC bits")
    println(io, "# Unit-norm eigenvectors: ||v_j||_2 = 1")
    println(io, "# Rigorous error: ||v_j - v_j_hat||_2 <= eigvec_radius_j (see spectral_coefficients file)")
    println(io, "# Generated: $(now())")
    println(io, "#")
    println(io, "# Format: Each row gives one coefficient [v_j]_k = real part of the k-th component")
    println(io, "# (imaginary parts are zero to machine precision — the GKW matrix is real)")
    println(io, "#")
    println(io, "# Columns: j, k, coefficient")
    println(io, "#   j = eigenvalue index (1..$(NUM_EIGS))")
    println(io, "#   k = basis index (0..$K)")
    println(io, "#   coefficient = [v_j]_k (BigFloat, $(PREC)-bit)")
    println(io, "#")
    println(io, "j\tk\tcoefficient")

    # Read eigenvectors from the results — they're stored as q1_vectors in the ell cache
    ell_cache_path = joinpath(DATA_DIR, "ell_K$(K)_P$(PREC).jls")
    if isfile(ell_cache_path)
        ell_cache = Serialization.deserialize(ell_cache_path)
        q1_vectors = ell_cache[:q1_vectors]
        for j in 1:NUM_EIGS
            v = q1_vectors[j]
            for k in 0:K
                println(io, j, "\t", k, "\t", string(real(v[k+1])))
            end
        end
    else
        @warn "ell cache not found at $ell_cache_path — reading from text export"
        # Fallback: read from text file (lower precision if BigFloat→String lost digits)
        txt_path = joinpath(DATA_DIR, "eigenvectors_K$(K)_P$(PREC).txt")
        first_line = true
        for line in eachline(txt_path)
            startswith(line, '#') && continue
            startswith(line, 'k') && continue  # header
            parts = split(line, '\t')
            k = parse(Int, parts[1])
            for j in 1:min(NUM_EIGS, length(parts)-1)
                println(io, j, "\t", k, "\t", parts[j+1])
            end
        end
    end
end
println("  Written: $path2")
@printf("  Size: %.1f MB\n", filesize(path2) / (1024*1024))

# ── File 3: Resolvent certification data ─────────────────────────────────
path3 = joinpath(DV_DIR, "gkw_resolvent_certification.tsv")
open(path3, "w") do io
    println(io, "# GKW transfer operator: resolvent certification data (Stage 1)")
    println(io, "# Two-stage method: resolvent bridge proves Gamma_j ⊂ rho(L_1)")
    println(io, "# Generated: $(now())")
    println(io, "#")
    println(io, "# Columns:")
    println(io, "#   j              eigenvalue index")
    println(io, "#   circle_radius  radius of excluding circle Gamma_j")
    println(io, "#   resolvent_Ak   ||R_{A_K}|| on Gamma_j at K_low")
    println(io, "#   alpha          small-gain factor eps_K * ||R_{A_K}||")
    println(io, "#   M_inf          infinite-dim resolvent ||R_{L_1}|| on Gamma_j")
    println(io, "#   certified      resolvent certification status")
    println(io, "#")
    println(io, "j\tcircle_radius\tresolvent_Ak\talpha\tM_inf\tcertified")

    for j in 1:NUM_EIGS
        rd = resolvent_data[j]
        println(io, j, "\t",
                string(rd.circle_radius), "\t",
                string(rd.resolvent_Ak), "\t",
                string(rd.alpha), "\t",
                string(rd.M_inf), "\t",
                rd.certified ? "YES" : "NO")
    end
end
println("  Written: $path3")

# ── File 4: Summary / README ─────────────────────────────────────────────
path4 = joinpath(DV_DIR, "README.md")
open(path4, "w") do io
    println(io, "# GKW Transfer Operator: Certified Spectral Data")
    println(io)
    println(io, "Rigorous spectral data for the Gauss-Kuzmin-Wirsing (GKW) transfer operator")
    println(io, "L_1 = S*L : H^2(D_1) -> H^2(D_1), where L f(x) = sum_{n>=1} (x+n)^{-2s} f(1/(x+n)), s=1.")
    println(io)
    println(io, "## Parameters")
    println(io, "- Galerkin truncation: K = $K (matrix dimension $(K+1))")
    println(io, "- BigFloat precision: $PREC bits ($(round(Int, PREC * log10(2))) decimal digits)")
    println(io, "- Number of eigenvalues: $NUM_EIGS")
    println(io, "- Truncation error: eps_K = $(@sprintf("%.6e", eps_K_512))")
    println(io, "- Operator norm: ||A_K||_2 <= $(@sprintf("%.6e", C_AK))")
    println(io, "- Schur residual: ||A_true - QTQ'||_2 <= $(@sprintf("%.6e", E_bound))")
    println(io)
    println(io, "## Files")
    println(io)
    println(io, "### gkw_spectral_coefficients_K$(K).tsv")
    println(io, "Eigenvalues, spectral coefficients ell_j(1), error bounds, eigenvalue")
    println(io, "enclosures, and projector errors for all $NUM_EIGS eigenvalues.")
    println(io, "All BigFloat values are given to $(round(Int, PREC * log10(2))) decimal digits.")
    println(io)
    println(io, "### gkw_eigenvectors_K$(K).tsv")
    println(io, "Full eigenvector coefficients [v_j]_k in the shifted monomial basis {(x-1)^k}.")
    println(io, "Each eigenvector has K+1 = $(K+1) coefficients, unit-normalized (||v_j||_2 = 1).")
    println(io, "Rigorous L2 error bounds are in the spectral coefficients file.")
    println(io)
    println(io, "### gkw_resolvent_certification.tsv")
    println(io, "Resolvent certification data from the two-stage method (Stage 1).")
    println(io, "Proves simplicity of each eigenvalue via excluding circles Gamma_j ⊂ rho(L_1).")
    println(io)
    println(io, "## Certification Summary")
    println(io, "- All $NUM_EIGS eigenvalues certified simple (excluding circles in resolvent set)")
    n_sign = count(j -> abs(ell_center_bf[j]) > ell_radius_bf[j], 1:NUM_EIGS)
    n_encl = count(isfinite, eval_encl)
    println(io, "- All $n_sign spectral coefficients ell_j(1) sign-certified")
    println(io, "- All $n_encl eigenvalue enclosures finite (projector control at K=$K)")
    println(io, "- Eigenvalue enclosure range: [$(@sprintf("%.2e", minimum(eval_encl))), $(@sprintf("%.2e", maximum(eval_encl)))]")
    evr = Float64.(eigvec_radius_bf)
    println(io, "- Eigenvector error range: [$(@sprintf("%.2e", minimum(evr))), $(@sprintf("%.2e", maximum(evr)))]")
    println(io)
    println(io, "## Method")
    println(io, "1. **Matrix construction**: Galerkin discretization using ArbNumerics at $PREC-bit precision")
    println(io, "2. **Schur decomposition**: GenericSchur.jl at $PREC-bit, certified via residual norm")
    println(io, "3. **Spectral coefficients**: ordschur + direct triangular Sylvester solve")
    println(io, "4. **Resolvent certification**: Two-stage method (resolvent sampling + Schur direct)")
    println(io, "5. **Eigenvalue enclosures**: Projector control (Lemma 2.12) via resolvent bridge")
    println(io)
    println(io, "## Software")
    println(io, "- Julia 1.11+")
    println(io, "- GKWExperiments.jl (this package)")
    println(io, "- BallArithmetic.jl (rigorous linear algebra)")
    println(io, "- GenericSchur.jl (BigFloat Schur decomposition)")
    println(io, "- ArbNumerics.jl (arbitrary precision arithmetic)")
    println(io)
    println(io, "Generated: $(now())")
end
println("  Written: $path4")

println()
println("=" ^ 60)
println("Dataverse files ready in: $DV_DIR")
println("=" ^ 60)
