# The certified spectral data of the Gauss-Kuzmin-Wirsing operator, from one entry point.
#
#   julia +1.12 --project=. -t 64 examples/gkw_spectrum.jl [mode]
#
# mode: `scratch` (default) computes every stage; `continue` reuses the stages already saved in the
# run directory and computes the rest; `recertify` keeps the saved frame and Schur pair (the
# floating-point choices) and recomputes every certified quantity from them.
#
# Stages (package functions, see their docstrings):
#   1. reduction at K_RED: assemble_gkw_ball, two_sided_frame (CertifiedPseudospectra, Float64),
#      refine_frame (BigFloat), far_block_bound, certify_split;
#   2. eigenvalues: certify_exterior on |z| = R (the count of eigenvalues outside), then for each
#      one a disc with a BigFloat centre, shrunk while count_disc certifies one eigenvalue, and
#      the bridge to L (certify_gkw_disc, N(z) with beta_K);
#   3. tail: the resolvent of L on |z| = R, so that ||R_N(n)|| <= M_R R^(n+1) for ||1|| = 1;
#   4. coefficients at K_COEF from one Schur pair (the Dataverse deposit at K = 1024):
#      schur_pair_defects once, then spectral_coefficient and normalized_eigenpair for each
#      eigenvalue, with M_A and theta carried from the reduction by the reverse transfer;
#   5. the CertifiedRecords record of the numbers the paper quotes, and data/web/.
#
# Output: ~/ResearchData/GKW_Data/<script>.<host>/, with data/, a README and the log.

using GKWExperiments, ArbNumerics, BallArithmetic, CertifiedPseudospectra, CertifiedRecords
using LinearAlgebra, GenericLinearAlgebra, GenericSchur, Printf, Serialization, Dates

const SCRIPT = splitext(basename(@__FILE__))[1]
const MODE = Symbol(get(ARGS, 1, "scratch"))
MODE in (:scratch, :continue, :recertify) || error("mode must be scratch, continue or recertify")

# ---------------------------------------------------------------------------- constants
const K_RED      = parse(Int, get(ENV, "GKW_K_RED", "2048"))   # reduction
const BITS_RED   = parse(Int, get(ENV, "GKW_BITS_RED", "1024"))
const NEIG       = parse(Int, get(ENV, "GKW_NEIG", "50"))      # eigenvalues certified
const KS         = 20                                           # singular vectors per side
const R_FRAME    = 1e-13                                        # Float64 eigendirections kept
const STEPS      = parse(Int, get(ENV, "GKW_STEPS", "400"))    # BigFloat subspace iteration
const N_SPLIT    = 5000                                         # splitting of C_2 and beta_K
const K_COEF     = parse(Int, get(ENV, "GKW_K_COEF", "1024"))  # Schur pair for the coefficients
const BITS_COEF  = 2048
const SCHUR_DIR  = joinpath(homedir(), "ResearchData", "GKW_Data", "dataverse_HKM3Y2")
const HOST = gethostname()
const RUN = joinpath(homedir(), "ResearchData", "GKW_Data", "$SCRIPT.K$K_RED.$HOST")
const CACHE = joinpath(RUN, "bulk")
mkpath(joinpath(RUN, "data")); mkpath(CACHE)

const LOG = open(joinpath(RUN, "$SCRIPT.$HOST.log"), MODE === :scratch ? "w" : "a")
say(args...) = (println(LOG, args...); println(args...); flush(LOG); flush(stdout))
const T0 = time()
header = run_header(GKWExperiments, "examples/$SCRIPT.jl"; mode = MODE, K_RED, BITS_RED, NEIG,
    KS, R_FRAME, STEPS, N_SPLIT, K_COEF, BITS_COEF)
say(header)

stage(name) = joinpath(CACHE, "$name.jls")
function cached(f, name; reuse = MODE === :continue)
    p = stage(name)
    if reuse && isfile(p)
        say("# stage $name: loaded from $p")
        return deserialize(p)
    end
    t = time()
    v = f()
    serialize(p, v)
    say(@sprintf("# stage %s: %.1f s", name, time() - t))
    return v
end
up(x) = Float64(x, RoundUp)

# ---------------------------------------------------------------------------- 1. reduction
setprecision(ArbFloat, BITS_RED); setprecision(BigFloat, BITS_RED)
Ab = cached(() -> assemble_gkw_ball(K_RED), "assemble")
Q = cached("frame"; reuse = MODE !== :scratch) do
    A64 = Float64.(BallArithmetic.mid(Ab))
    Q0, info = two_sided_frame(x -> A64 * x, x -> A64' * x, K_RED + 1, R_FRAME; ks = KS,
        droptol = 1e-14)
    say("# Float64 frame: $(info.neig) eigendirections, ks = $(info.ks), dim Q = $(info.dimQ)")
    refine_frame(Ab, Q0; steps = STEPS)
end
gbar, abar = cached(() -> far_block_bound(Ab, Q), "farblock")
sc = cached(() -> certify_split(LinOp(Ab), Q; far_bound = (gbar, abar)), "split")
eps_red = up(GKWExperiments._arb_to_float64_upper(compute_Δ(K_RED; N = N_SPLIT)))
beta_red = up(GKWExperiments._arb_to_float64_upper(compute_beta_K(K_RED; N = N_SPLIT)))
say(@sprintf("K = %d: ||G22|| <= %.3e, ||A|| <= %.6f, gamma1 <= %.3e, gamma2 <= %.3e, alpha <= %.3e",
    K_RED, sc.gbar, sc.abar, sc.γ1, sc.γ2, sc.α))
say(@sprintf("eps_K <= %.3e, beta_K <= %.6f", eps_red, beta_red))

# ---------------------------------------------------------------------------- 2. eigenvalues
# the radius of the exterior circle: between the far block and the NEIG-th eigenvalue of the model
λG = sort(eigvals(Matrix{Complex{BigFloat}}(BallArithmetic.mid(sc.M)) \
    Matrix{Complex{BigFloat}}(BallArithmetic.mid(sc.G))); by = abs, rev = true)
# R between the NEIG-th and the next eigenvalue of the model (or the far block), geometric mean
below = max(sc.gbar, length(λG) > NEIG ? Float64(abs(λG[NEIG + 1])) : 0.0)
Rext = sqrt(Float64(abs(λG[NEIG])) * below)
ext = cached(() -> certify_exterior(sc, Rext), "exterior")
say(@sprintf("|z| = R = %.3e: %d eigenvalues outside, ok = %s", Rext, ext.count, ext.ok))
ext.ok && ext.count == NEIG || error("the exterior count did not certify $NEIG eigenvalues")

discs = cached("discs") do
    out = []
    for (j, λ) in enumerate(λG[1:NEIG])
        # the isolation disc of certify_exterior, then smaller discs with a BigFloat centre
        D = ext.discs[argmin([abs(d.center - ComplexF64(λ)) for d in ext.discs])]
        iso = certify_gkw_disc(sc, Complex{BigFloat}(λ), BigFloat(D.radius); eps_K = eps_red,
            B_norm = beta_red)
        best = iso
        ρ = BigFloat(D.radius)
        while true
            ρ /= 1e4
            d = certify_gkw_disc(sc, Complex{BigFloat}(λ), ρ; eps_K = eps_red, B_norm = beta_red)
            (d.count_ok && d.count_AK == 1 && d.bridge_ok) || break
            best = d
        end
        say(@sprintf("  j = %2d: λ = %+.16e, isolation r = %.2e (α = %.1e), enclosure r = %.2e (α = %.1e)",
            j, Float64(real(λ)), Float64(iso.radius), iso.alpha, Float64(best.radius), best.alpha))
        push!(out, (; j, iso, tight = best))
    end
    out
end

# ---------------------------------------------------------------------------- 3. tail
tail = cached("tail") do
    chk = ext.exterior
    RA = up(1 / big(chk.floor))
    N = one_sided_resolvent_bound(RA, beta_red, Rext)
    M_R, ok = certified_resolvent_bound(N, eps_red)
    ok || error("the bridge failed on |z| = R")
    (; rho = Rext, M_R, prefactor = M_R)          # ||R_N(n)|| <= M_R R^(n+1), ||1|| = 1
end
say(@sprintf("tail: ||R_%d(n)|| <= %.3e * (%.3e)^(n+1)", NEIG, tail.prefactor, tail.rho))

# ---------------------------------------------------------------------------- 4. coefficients
setprecision(ArbFloat, BITS_COEF); setprecision(BigFloat, BITS_COEF)
Acoef = cached(() -> assemble_gkw_ball(K_COEF), "assemble_coef")
QT = cached("schur_pair"; reuse = MODE !== :scratch) do
    if K_COEF == 1024 && isdir(SCHUR_DIR)
        load_schur_pair(joinpath(SCHUR_DIR, "gkw_schur_Q_K1024.tsv.gz"),
            joinpath(SCHUR_DIR, "gkw_schur_T_K1024.tsv.gz"), K_COEF + 1)
    else
        F = schur(Complex{BigFloat}.(BallArithmetic.mid(Acoef)))
        (F.Z, F.T)
    end
end
δ, ε = cached(() -> schur_pair_defects(Acoef, QT[1], QT[2]), "schur_defects")
eps_coef = up(GKWExperiments._arb_to_float64_upper(compute_Δ(K_COEF; N = N_SPLIT)))
say(@sprintf("K = %d Schur pair: ||Q*Q - I|| <= %.3e, ||AQ - QT|| <= %.3e, eps_K <= %.3e",
    K_COEF, Float64(δ), Float64(ε), eps_coef))

coefs = cached("coefficients") do
    out = []
    dT = diag(QT[2])
    for D in discs
        iso = D.iso
        # ||R_L|| on the isolation circle, carried to K_COEF: ||R_{L_K}|| <= M/(1 - eps_K M),
        # which also bounds ||R_{A_K}|| (the compression to Ran Pi_K)
        RLK, _, okt = reverse_transfer_resolvent_bound(iso.resolvent_L, eps_coef)
        okt || error("reverse transfer failed for j = $(D.j)")
        r = Float64(iso.radius, RoundDown)
        θ, okθ = projector_approximation_error_rigorous(2 * r * Float64(π, RoundUp) * (1 + 4eps()),
            RLK, eps_coef)
        okθ || error("bridge term failed for j = $(D.j)")
        p = argmin(abs.(dT .- Complex{BigFloat}(iso.center)))
        abs(dT[p] - Complex{BigFloat}(iso.center)) < r || error("no Schur eigenvalue in disc $(D.j)")
        c = spectral_coefficient(QT[1], QT[2], p; δ, ε, M_A = RLK, r, theta = θ)
        ell1, v, duals = normalized_eigenpair(c)
        say(@sprintf("  j = %2d: ell_j(1) = %+.16e ± %.2e, ell_j(1) v_j(1) = %+.16e ± %.2e",
            D.j, Float64(BallArithmetic.mid(ell1)), Float64(BallArithmetic.rad(ell1)),
            Float64(real(BallArithmetic.mid(c.ell1))), Float64(BallArithmetic.rad(c.ell1))))
        push!(out, (; j = D.j, coef = c, ell1, v, duals))
    end
    out
end

# ---------------------------------------------------------------------------- 5. record
rows = Any[]
push!(rows, summary_row("K_red", "exact", K_RED), summary_row("eps_K_red", "upper", eps_red),
    summary_row("beta_K_red", "upper", beta_red), summary_row("gbar", "upper", sc.gbar),
    summary_row("gamma1", "upper", sc.γ1), summary_row("gamma2", "upper", sc.γ2),
    summary_row("R_exterior", "exact", Rext), summary_row("count_outside_R", "count", ext.count),
    summary_row("tail_prefactor", "upper", tail.prefactor))
for D in discs
    c = D.tight.center
    push!(rows, summary_row("lambda_$(D.j)_centre", "exact", real(Complex{BigFloat}(c))),
        summary_row("lambda_$(D.j)_radius", "upper", BigFloat(D.tight.radius)))
end
for C in coefs
    m, r = BallArithmetic.mid(C.ell1), BallArithmetic.rad(C.ell1)
    lo = setrounding(() -> m - r, BigFloat, RoundDown)
    hi = setrounding(() -> m + r, BigFloat, RoundUp)
    mp, rp = real(BallArithmetic.mid(C.coef.ell1)), BallArithmetic.rad(C.coef.ell1)
    push!(rows, summary_row("ell_$(C.j)_1_lo", "lo", lo), summary_row("ell_$(C.j)_1_hi", "hi", hi),
        summary_row("ell_$(C.j)_1_v_$(C.j)_1_lo", "lo", setrounding(() -> mp - rp, BigFloat, RoundDown)),
        summary_row("ell_$(C.j)_1_v_$(C.j)_1_hi", "hi", setrounding(() -> mp + rp, BigFloat, RoundUp)))
end
rec = joinpath(RUN, "data", "$SCRIPT.summary.$HOST.tsv")
isfile(rec) && MODE !== :continue && rm(rec)
open_record(rec, header * @sprintf("# wall clock %.1f s\n", time() - T0), SUMMARY_COLUMNS;
    dataverse_safe = false)
foreach(r -> append_record(rec, r), rows)
say("record: $rec")
say(@sprintf("# wall clock %.1f s", time() - T0))
close(LOG)
