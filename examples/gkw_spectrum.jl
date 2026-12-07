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
#   2. isolation: count_exterior on |z| = R (NEIG eigenvalues outside), then for each one a disc
#      with a BigFloat centre holding exactly one eigenvalue of A_K, and the bridge to L
#      (certify_gkw_disc, N(z) with beta_K), which gives M >= sup ||(z - L)^{-1}|| on it;
#   3. tail: the resolvent of L on |z| = R, so that ||R_N(n)|| <= M_R R^(n+1) ||Q_N 1||;
#   4. eigenvectors: a left frame by refine_frame on A_K^T, right and left eigenvectors from the
#      two compressions, and residual_projector (the residual lemma) for P_j and lambda_j;
#   5. the CertifiedRecords record, and the deposit files in schema gkw-certified/2.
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
const ASM_EXTRA  = K_RED + 64                                   # assembly precision: + these bits
const NEIG       = parse(Int, get(ENV, "GKW_NEIG", "50"))      # eigenvalues certified
const KS         = 20                                           # singular vectors per side
const R_FRAME    = 1e-13                                        # Float64 eigendirections kept
const STEPS      = parse(Int, get(ENV, "GKW_STEPS", "400"))    # BigFloat subspace iteration
const N_SPLIT    = 5000                                         # splitting of C_2 and beta_K
# warm start: a directory holding the Schur pair gkw_schur_{Q,T}_K<WARM_K>.tsv.gz of the leading
# block A_<WARM_K> (the Dataverse deposit); the right frame then starts from it
# (schur_start_frame) and takes STEPS_WARM steps instead of STEPS, and so does the left frame when
# GKW_WARM_LEFT=true. Otherwise the Float64 frames start the iteration, with STEPS steps.
const WARM       = get(ENV, "GKW_WARM", "")
const WARM_K     = parse(Int, get(ENV, "GKW_WARM_K", "1024"))
const STEPS_WARM = parse(Int, get(ENV, "GKW_STEPS_WARM", "20"))
const WARM_LEFT  = parse(Bool, get(ENV, "GKW_WARM_LEFT", "false"))
const HOST = gethostname()
const RUN = joinpath(homedir(), "ResearchData", "GKW_Data", "$SCRIPT.K$K_RED.$HOST")
const CACHE = joinpath(RUN, "bulk")
mkpath(joinpath(RUN, "data")); mkpath(CACHE)

const LOG = open(joinpath(RUN, "$SCRIPT.$HOST.log"), MODE === :scratch ? "w" : "a")
say(args...) = (println(LOG, args...); println(args...); flush(LOG); flush(stdout))
const T0 = time()
header = run_header(GKWExperiments, "examples/$SCRIPT.jl"; mode = MODE, K_RED, BITS_RED,
    ASM_EXTRA, NEIG, KS, R_FRAME, STEPS, N_SPLIT, WARM, WARM_K, STEPS_WARM, WARM_LEFT)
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

# the start of refine_frame: the Float64 frame Q0, or the warm start with as many columns, and the
# number of steps; ||M X - X X*MX||_F of the start and of the result go to the log (a diagnostic)
warm(side) = !isempty(WARM) && (side === :right || WARM_LEFT)
function start_frame(Q0, side)
    warm(side) || return Q0, STEPS
    Qs, Ts = load_schur_pair(joinpath(WARM, "gkw_schur_Q_K$WARM_K.tsv.gz"),
        joinpath(WARM, "gkw_schur_T_K$WARM_K.tsv.gz"), WARM_K + 1)
    return schur_start_frame(Qs, Ts, size(Q0, 2), K_RED + 1; side), STEPS_WARM
end
function frame_residual(M, F)
    X = Matrix(qr(Matrix{BigFloat}(F)).Q)[:, 1:size(F, 2)]
    Y = similar(X)
    Threads.@threads for j in axes(X, 2)
        Y[:, j] = M * X[:, j]
    end
    return Float64(norm(Y - X * (X' * Y)))
end
function refine_logged(Ab, Q0, side)
    S, steps = start_frame(Q0, side)
    Am = BallArithmetic.mid(Ab)
    say(@sprintf("# %s frame: start %s, %d columns, residual %.3e; %d steps", side,
        warm(side) ? "warm K = $WARM_K" : "Float64", size(S, 2), frame_residual(Am, S), steps))
    Q = refine_frame(Ab, S; steps)
    say(@sprintf("# %s frame: residual after %d steps %.3e", side, steps, frame_residual(Am, Q)))
    return Q
end

# ---------------------------------------------------------------------------- 1. reduction
setprecision(ArbFloat, BITS_RED); setprecision(BigFloat, BITS_RED)
# checkpoints of the assembly, one file per block of 64 columns; scratch starts them afresh
const BLOCKS = joinpath(CACHE, "assemble_blocks.K$(K_RED).bits$(BITS_RED).extra$(ASM_EXTRA)")
MODE === :scratch && rm(BLOCKS; recursive = true, force = true)
mkpath(BLOCKS)
blockfile(k1, k2) = joinpath(BLOCKS, "cols_$(k1)_$(k2).jls")
function load_block(k1, k2)
    isfile(blockfile(k1, k2)) || return nothing
    say("# assemble: columns $k1:$k2 loaded")
    return deserialize(blockfile(k1, k2))
end
function save_block(k1, k2, B)
    serialize(blockfile(k1, k2) * ".tmp", B)
    mv(blockfile(k1, k2) * ".tmp", blockfile(k1, k2); force = true)
    say(@sprintf("# assemble: columns %d:%d saved, %.1f s", k1, k2, time() - T0))
end
Ab = cached(() -> assemble_gkw_ball(K_RED; extra_bits = ASM_EXTRA, load_block, save_block),
    "assemble")
Q = cached("frame"; reuse = MODE !== :scratch) do
    A64 = Float64.(BallArithmetic.mid(Ab))
    Q0, info = two_sided_frame(x -> A64 * x, x -> A64' * x, K_RED + 1, R_FRAME; ks = KS,
        droptol = 1e-14)
    say("# Float64 frame: $(info.neig) eigendirections, ks = $(info.ks), dim Q = $(info.dimQ)")
    refine_logged(Ab, Q0, :right)
end
gbar, abar = cached(() -> far_block_bound(Ab, Q), "farblock")
sc = cached(() -> certify_split(LinOp(Ab), Q; far_bound = (gbar, abar)), "split")
eps_red = up(GKWExperiments._arb_to_float64_upper(compute_Δ(K_RED; N = N_SPLIT)))
beta_red = up(GKWExperiments._arb_to_float64_upper(compute_beta_K(K_RED; N = N_SPLIT)))
say(@sprintf("K = %d: ||G22|| <= %.3e, ||A|| <= %.6f, gamma1 <= %.3e, gamma2 <= %.3e, alpha <= %.3e",
    K_RED, sc.gbar, sc.abar, sc.γ1, sc.γ2, sc.α))
say(@sprintf("eps_K <= %.3e, beta_K <= %.6f", eps_red, beta_red))

# ---------------------------------------------------------------------------- 2. isolation
model_eigs(G, M) = eigen(Matrix{Complex{BigFloat}}(BallArithmetic.mid(M)) \
                         Matrix{Complex{BigFloat}}(BallArithmetic.mid(G)))
Er = model_eigs(sc.G, sc.M)
ord = sortperm(abs.(Er.values); rev = true)
λG = Er.values[ord]
below = max(sc.gbar, length(λG) > NEIG ? Float64(abs(λG[NEIG + 1])) : 0.0)
Rext = sqrt(Float64(abs(λG[NEIG])) * below)
cnt_ext, ok_ext, chk_ext = cached(() -> count_exterior(sc, Rext), "exterior")
say(@sprintf("|z| = R = %.3e: %d eigenvalues of A_K outside, ok = %s", Rext, cnt_ext, ok_ext))
(ok_ext && cnt_ext == NEIG) || error("the exterior count did not certify $NEIG eigenvalues")

discs = cached("discs") do
    out = []
    for j in 1:NEIG
        λ = λG[j]
        dmin = minimum(abs(λ - λG[i]) for i in 1:NEIG if i != j; init = BigFloat(Inf))
        r = min(dmin, abs(λ) - Rext) * BigFloat(0.45)
        d = certify_gkw_disc(sc, Complex{BigFloat}(λ), r; eps_K = eps_red, B_norm = beta_red)
        (d.count_ok && d.count_AK == 1 && d.bridge_ok) || error("isolation failed for j = $j")
        say(@sprintf("  j = %2d: λ ≈ %+.16e, r = %.3e, α = %.2e, M_L = %.3e", j,
            Float64(real(λ)), Float64(r), d.alpha, d.resolvent_L))
        push!(out, d)
    end
    out
end

# ---------------------------------------------------------------------------- 3. tail
tail = cached("tail") do
    RA = up(1 / big(chk_ext.floor))
    N = one_sided_resolvent_bound(RA, beta_red, Rext)
    M_R, ok = certified_resolvent_bound(N, eps_red)
    ok || error("the bridge failed on |z| = R")
    (; rho = Rext, M_tail = M_R)
end
say(@sprintf("tail: sup_{|z|=R} ||(z - L)^{-1}|| <= %.3e, R = %.3e", tail.M_tail, tail.rho))

# ---------------------------------------------------------------------------- 4. eigenvectors
W = cached("left_frame"; reuse = MODE !== :scratch) do
    At = BallMatrix(Matrix(transpose(BallArithmetic.mid(Ab))), Matrix(transpose(BallArithmetic.rad(Ab))))
    A64 = Float64.(BallArithmetic.mid(At))
    W0, info = two_sided_frame(x -> A64 * x, x -> A64' * x, K_RED + 1, R_FRAME; ks = KS,
        droptol = 1e-14)
    refine_logged(At, W0, :left)
end
pairs = cached("eigenpairs") do
    Am = BallArithmetic.mid(Ab)
    Atm = Matrix(transpose(Am))
    El = eigen(Matrix{Complex{BigFloat}}(W' * W) \ Matrix{Complex{BigFloat}}(W' * (Atm * W)))
    out = []
    for (j, d) in enumerate(discs)
        x = Q * Er.vectors[:, ord[j]]
        il = argmin(abs.(El.values .- λG[j]))
        w = W * El.vectors[:, il]
        λ̂ = (transpose(w) * (Am * x)) / (transpose(w) * x)        # Rayleigh quotient
        rp = residual_projector(Ab, x, conj.(w), λ̂; eps_K = eps_red, beta_K = beta_red,
            M = d.resolvent_L)
        rp.ok || error("the residual lemma failed for j = $j")
        say(@sprintf("  j = %2d: |λ - λ̂| <= %.3e, ||P - x̂ŵ*|| <= %.3e, ρ_r = %.2e, ρ_l = %.2e",
            j, Float64(rp.lambda_err), Float64(rp.proj_err), Float64(rp.rho_r), Float64(rp.rho_l)))
        push!(out, rp)
    end
    out
end

# ---------------------------------------------------------------------------- 5. output
# normalisation of the schema: v̂ unit with v̂(1) > 0, û(v̂) = 1, so v̂ ⊗ û = x̂ ŵ*
function normalise(rp)
    xm = BallArithmetic.mid.(rp.x); wm = BallArithmetic.mid.(rp.w)
    s = sign(real(xm[1])) * sqrt(sum(abs2, xm))
    v = xm / s
    u = wm * conj(s)                       # û* = conj(s) ŵ*
    return v, u
end
eigdata = [normalise(rp) for rp in pairs]
stamp = ["schema: gkw-certified/2", "K = $K_RED", "precision_bits = $BITS_RED",
    "GKWExperiments $(readchomp(`git -C $(pkgdir(GKWExperiments)) rev-parse HEAD`))",
    "date $(now())", "host $HOST", "driver examples/$SCRIPT.jl"]
fmtmid(x) = string(BigFloat(real(x)))
fmtrad(x) = @sprintf("%.6e", Float64(x, RoundUp))
dd = joinpath(RUN, "data")
open(joinpath(dd, "gkw_spectral_data.$SCRIPT.$HOST.tsv"), "w") do io
    foreach(l -> println(io, "# ", l), stamp)
    println(io, "# _finite columns are not computed by this driver (NaN)")
    println(io, join(["j", "lambda_mid", "lambda_rad", "circle_center", "circle_radius", "eps_K",
        "resolvent_sup_LK", "alpha", "resolvent_sup_L", "proj_err_L_LK", "proj_rad_L", "ell1_mid",
        "ell1_rad_finite", "P1_rad_L", "v_rad_finite", "v_rad_L", "ell1_sign_certified"], '\t'))
    for (j, (rp, d, (v, u))) in enumerate(zip(pairs, discs, eigdata))
        # the lemma bounds P − x̂ŵ* for the exact ŵ in the ball rp.w; the files carry its midpoint
        pe = setrounding(BigFloat, RoundUp) do
            rp.proj_err + rp.nx * sqrt(sum(BallArithmetic.rad(b)^2 for b in rp.w))
        end
        vrad = setrounding(() -> 2pe / (1 - pe), BigFloat, RoundUp)
        ell1 = conj(u[1])                  # û((x−1)^0)
        sgn = abs(real(ell1)) > pe ? "YES" : "NO"
        println(io, join([j, fmtmid(rp.lambda), fmtrad(rp.lambda_err), fmtmid(d.center),
            fmtrad(d.radius), fmtrad(eps_red), fmtrad(d.resolvent_LK), fmtrad(d.alpha),
            fmtrad(d.resolvent_L), "NaN", fmtrad(pe), fmtmid(ell1), "NaN", fmtrad(pe), "NaN",
            fmtrad(vrad), sgn], '\t'))
    end
end
for (name, vec) in (("gkw_eigenvectors", e -> e[1]), ("gkw_duals", e -> conj.(e[2])))
    open(joinpath(dd, "$name.$SCRIPT.$HOST.tsv"), "w") do io
        foreach(l -> println(io, "# ", l), stamp)
        println(io, "j\tk\tvalue")
        for (j, e) in enumerate(eigdata), (k, c) in enumerate(vec(e))
            println(io, j, '\t', k - 1, '\t', fmtmid(c))
        end
    end
end
# tail: ||R_N(n) f|| <= rho^(n+1) M_tail ||Q_N f||, Q_N = I − Σ P_j
Pe = sum(rp.proj_err for rp in pairs)
Q1 = setrounding(BigFloat, RoundUp) do
    r1 = zeros(Complex{BigFloat}, K_RED + 1); r1[1] = 1
    for (v, u) in eigdata
        r1 .-= v .* conj(u[1])
    end
    sqrt(sum(abs2, r1)) + Pe
end
Qn = setrounding(BigFloat, RoundUp) do
    1 + sum(sqrt(sum(abs2, v)) * sqrt(sum(abs2, u)) for (v, u) in eigdata) + Pe
end
open(joinpath(dd, "gkw_tail.$SCRIPT.$HOST.tsv"), "w") do io
    foreach(l -> println(io, "# ", l), stamp)
    println(io, "key\tvalue")
    for (k, v) in (("N", NEIG), ("rho", fmtrad(tail.rho)), ("M_tail", fmtrad(tail.M_tail)),
            ("Q1_norm", fmtrad(Q1)), ("Q_norm", fmtrad(Qn)), ("K", K_RED),
            ("precision_bits", BITS_RED), ("eps_K", fmtrad(eps_red)))
        println(io, k, '\t', v)
    end
end

rows = Any[]
push!(rows, summary_row("K_red", "exact", K_RED), summary_row("eps_K_red", "upper", eps_red),
    summary_row("beta_K_red", "upper", beta_red), summary_row("gbar", "upper", sc.gbar),
    summary_row("gamma1", "upper", sc.γ1), summary_row("gamma2", "upper", sc.γ2),
    summary_row("R_exterior", "exact", Rext), summary_row("count_outside_R", "count", cnt_ext),
    summary_row("M_tail", "upper", tail.M_tail))
for (j, rp) in enumerate(pairs)
    push!(rows, summary_row("lambda_$(j)_mid", "exact", real(BigFloat(real(rp.lambda)))),
        summary_row("lambda_$(j)_rad", "upper", rp.lambda_err),
        summary_row("proj_$(j)_rad", "upper", rp.proj_err))
end
rec = joinpath(dd, "$SCRIPT.summary.$HOST.tsv")
isfile(rec) && rm(rec)
open_record(rec, header * @sprintf("# wall clock %.1f s\n", time() - T0), SUMMARY_COLUMNS;
    dataverse_safe = false)
foreach(r -> append_record(rec, r), rows)
say("record: $rec")
say(@sprintf("# wall clock %.1f s", time() - T0))
close(LOG)
