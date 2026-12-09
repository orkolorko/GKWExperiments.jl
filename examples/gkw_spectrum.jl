# The certified spectral data of the Gauss-Kuzmin-Wirsing operator, from one entry point.
#
#   julia +1.12 --project=. -t 64 examples/gkw_spectrum.jl [mode]
#
# mode: `scratch` (default) computes every stage; `continue` reuses the stages already saved in the
# run directory and computes the rest; `recertify` keeps the saved frame and Schur pair (the
# floating-point choices) and recomputes every certified quantity from them.
#
# Stages (package functions, see their docstrings):
#   1. reduction at K_RED: assemble_gkw_ball; R between the NEIG-th and the next Ritz value of a
#      BigFloat Arnoldi on the midpoint; the search for k_s of sec:depth (depth_search), each trial
#      a BigFloat two_sided_frame on the midpoint (CertifiedPseudospectra), far_block_bound (one
#      rigorous SVD), certify_split with the Schur count of the compression, and count_exterior
#      on |z| = R;
#   2. isolation: NEIG eigenvalues outside |z| = R (from the search), then for each one a disc
#      with a BigFloat centre holding exactly one eigenvalue of A_K, and the bridge to L
#      (certify_gkw_disc, N(z) with beta_K), which gives M >= sup ||(z - L)^{-1}|| on it;
#   3. tail: the resolvent of L on |z| = R, so that ||R_N(n)|| <= M_R R^(n+1) ||Q_N 1||, and
#      M_A >= sup ||(z - A_K)^{-1}|| on |z| = R, the resolvent of the matrix alone;
#   4. eigenvectors: a left frame by two_sided_frame on A_K^T in BigFloat, at the k_s and R of the
#      search; right and left eigenvectors from the
#      two compressions, and residual_projector (the residual lemma) for P_j and lambda_j;
#   5. the deposit files in schema gkw-certified/2;
#   6. the distribution functions G_n(x) = int_0^x L^n 1, from the deposit read back by GKWData:
#      partial_distribution at x = 0, 1/128, ..., 1 and expansion_error, the bound on the error
#      in the sup norm on [0, 1] (the tail by prop:tail-one-space with M_A, and the error of each
#      computed lambda_j and P_j);
#   7. the CertifiedRecords record.
#
# A run in mode `continue` or `recertify` writes its files with the mode in the name
# (gkw_tail.gkw_spectrum.continue.<host>.tsv, ...), so that the files of the run from scratch
# are kept; the eigenvector and dual deposits are not written again when those of the run from
# scratch are present.
#
# Output: ~/ResearchData/GKW_Data/<script>.K<K_RED>.N<NEIG>.<host>/, with data/, a README and the log.

using GKWExperiments, ArbNumerics, BallArithmetic, CertifiedPseudospectra, CertifiedRecords
using LinearAlgebra, GenericLinearAlgebra, GenericSchur, Printf, Serialization, Dates, Distributed

const SCRIPT = splitext(basename(@__FILE__))[1]
const MODE = Symbol(get(ARGS, 1, "scratch"))
MODE in (:scratch, :continue, :recertify) || error("mode must be scratch, continue or recertify")

# ---------------------------------------------------------------------------- constants
const K_RED      = parse(Int, get(ENV, "GKW_K_RED", "2048"))   # reduction
const BITS_RED   = parse(Int, get(ENV, "GKW_BITS_RED", "1024"))
const ASM_EXTRA  = K_RED + 64                                   # assembly precision: + these bits
const NEIG       = parse(Int, get(ENV, "GKW_NEIG", "50"))      # eigenvalues certified
const LEIG       = 2NEIG + 20                                   # BigFloat Arnoldi steps
const N_SPLIT    = 5000                                         # splitting of C_2 and beta_K
const HOST = gethostname()
# the circle samples on other machines: GKW_WORKERS = "ibis:28 albatross:28" adds that many Julia
# processes on each host over ssh, from the clone of this repository at the same path, with the
# system Julia 1.12 that wtools' julia-sync keeps at /usr/local/bin/julia-1.12;
# empty (default) evaluates them on the local threads
const WORKERS = String.(split(get(ENV, "GKW_WORKERS", "")))
# one directory per (K, NEIG): the stages after the assembly depend on NEIG through R
const RUN = joinpath(homedir(), "ResearchData", "GKW_Data", "$SCRIPT.K$K_RED.N$NEIG.$HOST")
const CACHE = joinpath(RUN, "bulk")
mkpath(joinpath(RUN, "data")); mkpath(CACHE)

const LOG = open(joinpath(RUN, "$SCRIPT.$HOST.log"), MODE === :scratch ? "w" : "a")
say(args...) = (println(LOG, args...); println(args...); flush(LOG); flush(stdout))
const T0 = time()
const TAG = MODE === :scratch ? "" : ".$MODE"   # in the names of the files this run writes
# the commit the run starts from; the data files are written hours later, when HEAD may have moved
const COMMIT = readchomp(`git -C $(pkgdir(GKWExperiments)) rev-parse HEAD`)
header = run_header(GKWExperiments, "examples/$SCRIPT.jl"; mode = MODE, K_RED, BITS_RED,
    ASM_EXTRA, NEIG, LEIG, N_SPLIT, WORKERS = join(WORKERS, " "))
say(header)

if isempty(WORKERS)
    circle_kw(sc) = (;)
else
    const PROJECT = dirname(@__DIR__)
    for w in WORKERS
        h, n = split(w, ":")
        addprocs([(String(h), parse(Int, n))]; tunnel = true, dir = PROJECT,
            exename = "/usr/local/bin/julia-1.12",
            exeflags = `--project=$PROJECT --threads=1 --startup-file=no`)
    end
    @everywhere using CertifiedPseudospectra
    const POOL = WorkerPool(workers())
    hosts = [remotecall_fetch(gethostname, p) for p in workers()]
    say("# circle samples on ", join(["$h x $(count(==(h), hosts))" for h in unique(hosts)], ", "))
    circle_kw(sc) = (; evaluate = distributed_sigma11(POOL, sc))
end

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
const NN = K_RED + 1
Amid = BallArithmetic.mid(Ab)
Amul, Aadj = threaded_matvecs(Amid)

# R: between the NEIG-th and the next Ritz value, by modulus, of LEIG BigFloat Arnoldi steps on the
# midpoint (a floating-point choice; the count outside |z| = R is certified below)
ritz = cached("ritz"; reuse = MODE !== :scratch) do
    W, θ = eigendirections(Amul, NN, 0; L = LEIG, T = BigFloat)
    (; W, θ)
end
θs = sort(abs.(ritz.θ); rev = true)
const R_EXT = Float64(sqrt(θs[NEIG] * θs[NEIG + 1]))
say(@sprintf("# R = %.3e, between Ritz values %.3e and %.3e", R_EXT, Float64(θs[NEIG]),
    Float64(θs[NEIG + 1])))

# k0 = #{σ_i(A) ≥ R} from BigFloat Golub-Kahan-Lanczos, doubling its length until a Ritz singular
# value falls below R
k0 = cached("k0"; reuse = MODE !== :scratch) do
    L = LEIG
    while true
        σ = last(gkl(Amul, Aadj, NN, L; T = BigFloat))
        (minimum(σ) < R_EXT || L >= NN) && return count(>=(R_EXT), σ)
        L = min(NN, 2L)
    end
end
say("# k0 = #{σ_i >= R} = $k0")

# the eigendirections of Definition def:Q, |θ| > R, from the Arnoldi above
Wλ = let sel = findall(t -> abs(t) > R_EXT, ritz.θ)
    W = ritz.W[:, vcat(sel, sel .+ length(ritz.θ))]   # eigendirections keeps Re and Im columns
    W
end
# the whole cover of each circle (CircleTrace: every sample and every arc tested), kept in memory
# by the stages that run the checks and cached apart from them (stages "exterior_trace",
# "disc_traces"), so that the caches of runs from before the traces existed stay readable: a
# continue run with no trace cached checks the circle again from the cached certificate and stops
# if the floor differs from the one on record
const EXT_TRACE = Dict{Int, CircleTrace}()
const DISC_TRACE = Dict{Int, CircleTrace}()
function trial(ks)
    Q = cached("frame_ks$ks"; reuse = MODE !== :scratch) do
        Q, info = two_sided_frame(Amul, Aadj, NN, R_EXT; ks, keig = false, extra = Wλ,
            T = BigFloat, droptol = 1e-14)
        Q
    end
    # the far block (one rigorous SVD, the expensive part) is cached apart from the split and the
    # count, so that a change in the latter does not repeat it
    gbar, abar = cached(() -> far_block_bound(Ab, Q), "far_ks$ks")
    c = cached("cert_ks$ks") do
        gbar < R_EXT || return (; gbar, abar, sc = nothing, count = -1, ok = false, chk = nothing)
        # the counts from the diagonal of a Schur pair of the compression (SchurCount), carried to
        # A_K by the SVD floor on each circle
        sc = certify_split(LinOp(Ab), Q; far_bound = (gbar, abar), compression = :schur)
        t = CircleTrace()
        count, ok, chk = count_exterior(sc, R_EXT; trace = t, circle_kw(sc)...)
        EXT_TRACE[ks] = t
        (; gbar, abar, sc, count, ok, chk)
    end
    say(@sprintf("# trial ks = %d: dim Q = %d, ||G22|| <= %.3e, count outside |z| = R: %d, ok = %s",
        ks, size(Q, 2), c.gbar, c.count, c.ok))
    return (; g_ok = c.gbar < R_EXT, cover_ok = c.ok, Q, c...)
end
const KSMAX = (NN ÷ 2 - NEIG) ÷ 2                  # dim Q about n/2 (rem:limits), as in effective_frame.jl
KS, best, hist = depth_search(trial; k0, kmax = KSMAX)
say("# depth search: ks = $KS, trials $(first.(hist))")
KS >= 0 || error("the depth search reached the cap ks = $KSMAX")
Q, sc = best.Q, best.sc
# ε_K >= ||L − L_K||, the Arb enclosure of compute_Δ rounded up: eps_big in BigFloat (midpoint +
# radius, RoundUp) for the residual lemma and the tail file read by GKWData; eps_red, its Float64
# upper bound, for the disc and circle certificates, where it does not limit the radii
Δ_red = compute_Δ(K_RED; N = N_SPLIT)
eps_big = GKWExperiments._arb_to_bigfloat_upper(Δ_red)
eps_red = up(GKWExperiments._arb_to_float64_upper(Δ_red))
beta_red = up(GKWExperiments._arb_to_float64_upper(compute_beta_K(K_RED; N = N_SPLIT)))
say(@sprintf("K = %d: ||G22|| <= %.3e, ||A|| <= %.6f, gamma1 <= %.3e, gamma2 <= %.3e, alpha <= %.3e",
    K_RED, sc.gbar, sc.abar, sc.γ1, sc.γ2, sc.α))
say(@sprintf("eps_K <= %.3e (Float64 %.3e), beta_K <= %.6f", eps_big, eps_red, beta_red))

# ---------------------------------------------------------------------------- 2. isolation
model_eigs(G, M) = eigen(Matrix{Complex{BigFloat}}(BallArithmetic.mid(M)) \
                         Matrix{Complex{BigFloat}}(BallArithmetic.mid(G)))
Er = model_eigs(sc.G, sc.M)
ord = sortperm(abs.(Er.values); rev = true)
λG = Er.values[ord]
Rext = R_EXT
cnt_ext, ok_ext, chk_ext = best.count, best.ok, best.chk
say(@sprintf("|z| = R = %.3e: %d eigenvalues of A_K outside, ok = %s", Rext, cnt_ext, ok_ext))
(ok_ext && cnt_ext == NEIG) || error("the exterior count did not certify $NEIG eigenvalues")

const CKW = circle_kw(sc)
discs = cached("discs") do
    out = []
    for j in 1:NEIG
        # real centres (rem:real-eigenvalues): the eigenvalues of the real compression come out
        # with imaginary part exactly 0, and anything else stops the run
        iszero(imag(λG[j])) || error("the centre of disc $j is not real: $(λG[j])")
        λ = real(λG[j])
        dmin = minimum(abs(λ - λG[i]) for i in 1:NEIG if i != j; init = BigFloat(Inf))
        r = min(dmin, abs(λ) - Rext) * BigFloat(0.45)
        t = CircleTrace()
        d = certify_gkw_disc(sc, λ, r; eps_K = eps_red, B_norm = beta_red, trace = t, CKW...)
        DISC_TRACE[j] = t
        (d.count_ok && d.count_AK == 1 && d.bridge_ok) || error("isolation failed for j = $j")
        say(@sprintf("  j = %2d: λ ≈ %+.16e, r = %.3e, α = %.2e, M_L = %.3e", j,
            Float64(real(λ)), Float64(r), d.alpha, d.resolvent_L))
        push!(out, d)
    end
    out
end

all(d -> iszero(imag(d.center)), discs) || error("a disc centre is not real")

ext_trace = cached("exterior_trace") do
    haskey(EXT_TRACE, KS) && return EXT_TRACE[KS]
    t = CircleTrace()
    _, _, chk = count_exterior(sc, R_EXT; trace = t, circle_kw(sc)...)
    chk.floor == chk_ext.floor || error("the exterior circle checked again: floor $(chk.floor), on record $(chk_ext.floor)")
    t
end
disc_traces = cached("disc_traces") do
    map(enumerate(discs)) do (j, d)
        haskey(DISC_TRACE, j) && return DISC_TRACE[j]
        t = CircleTrace()
        _, _, chk = count_disc(sc, d.center, d.radius; trace = t, CKW...)
        chk.floor == d.floor || error("disc $j checked again: floor $(chk.floor), on record $(d.floor)")
        say(@sprintf("  disc %d checked again: %d samples, floor %.6e", j, length(t.samples), chk.floor))
        t
    end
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
# M_A >= sup_{|z|=R} ||(zI - A_K)^{-1}||, the resolvent of the matrix alone on the circle of the
# exterior count: 1 / (the certified floor of sigma_min(A_K - z) on the whole circle), rounded up
const M_A = up(1 / big(chk_ext.floor))
say(@sprintf("tail: sup_{|z|=R} ||(z - A_K)^{-1}|| <= %.3e (M_A)", M_A))

# ---------------------------------------------------------------------------- 4. eigenvectors
W = cached("left_frame"; reuse = MODE !== :scratch) do
    # A_K is real, so A_K^T x = A_K^* x: the frame of A_K^T from the same two products, swapped
    W, info = two_sided_frame(Aadj, Amul, NN, R_EXT; ks = KS, Leig = LEIG, T = BigFloat,
        droptol = 1e-14)
    say("# left frame: $(info.neig) eigendirections, ks = $(info.ks), dim = $(info.dimQ)")
    W
end
# the residual lemma integrates 1/(z − λ̂) over Γ_j = {|z − c_j| = r_j}: it needs λ̂ inside Γ_j,
# |λ̂ − c_j| < r_j (checked, rounding up), and sup_Γ ||(z − L)^{-1}|| |z − λ̂|^{-1} r_j <=
# M_j r_j/(r_j − |λ̂ − c_j|), which is the M passed. (The stage "eigenpairs" of runs before this
# change passed M_j alone; the stage "eigenpairs_centred" passed the Float64 ε_K.)
pairs = cached("eigenpairs_centred_epsbig") do
    Am = BallArithmetic.mid(Ab)
    Atm = Matrix(transpose(Am))
    El = eigen(Matrix{Complex{BigFloat}}(W' * W) \ Matrix{Complex{BigFloat}}(W' * (Atm * W)))
    out = []
    for (j, d) in enumerate(discs)
        x = Q * Er.vectors[:, ord[j]]
        il = argmin(abs.(El.values .- λG[j]))
        w = W * El.vectors[:, il]
        λ̂ = (transpose(w) * (Am * x)) / (transpose(w) * x)        # Rayleigh quotient
        dist = setrounding(() -> abs(λ̂ - d.center), BigFloat, RoundUp)
        r = BigFloat(d.radius)
        dist < r || error("the Rayleigh quotient of j = $j is not inside its circle")
        Mj = setrounding(BigFloat, RoundUp) do
            BigFloat(d.resolvent_L) * r / setrounding(() -> r - dist, BigFloat, RoundDown)
        end
        rp = residual_projector(Ab, x, conj.(w), λ̂; eps_K = eps_big, beta_K = beta_red, M = Mj)
        rp.ok || error("the residual lemma failed for j = $j")
        say(@sprintf("  j = %2d: |λ - λ̂| <= %.3e, ||P - x̂ŵ*|| <= %.3e, ρ_r = %.2e, ρ_l = %.2e",
            j, Float64(rp.lambda_err), Float64(rp.proj_err), Float64(rp.rho_r), Float64(rp.rho_l)))
        push!(out, rp)
    end
    out
end

# ---------------------------------------------------------------------------- 5. deposit
# normalisation of the schema: v̂ unit with v̂(1) > 0, û(v̂) = 1, so that v̂ ⊗ û = x̂ ŵ* up to the
# rounding of the scaling, which δ bounds: with x̂ = xm, ŵ = wm (midpoints) and the scale s,
# ||v û* − x̂ŵ*|| <= ||v − x̂/s|| ||û|| + (||v|| + ||v − x̂/s||) ||û − ŵ conj(s)||, in balls
function normalise(rp)
    xm = BallArithmetic.mid.(rp.x); wm = BallArithmetic.mid.(rp.w)
    s = sign(real(xm[1])) * sqrt(sum(abs2, xm))
    v = xm / s
    u = wm * conj(s)                       # û* = conj(s) ŵ*
    E = Complex{BigFloat}
    b(z) = Ball(E(z), zero(BigFloat))
    nrm(bs) = setrounding(() -> sqrt(sum(abs(BallArithmetic.mid(q))^2 for q in bs)) +
                                sqrt(sum(BallArithmetic.rad(q)^2 for q in bs)), BigFloat, RoundUp)
    dv = nrm([b(v[k]) - b(xm[k]) / b(s) for k in eachindex(v)])
    du = nrm([b(u[k]) - b(wm[k]) * conj(b(s)) for k in eachindex(u)])
    nv, nu = nrm(b.(v)), nrm(b.(u))
    δ = setrounding(() -> dv * nu + (nv + dv) * du, BigFloat, RoundUp)
    return v, u, δ
end
eigdata = [normalise(rp) for rp in pairs]
stamp = ["schema: gkw-certified/2", "K = $K_RED", "precision_bits = $BITS_RED",
    "GKWExperiments $COMMIT",
    "date $(now())", "host $HOST", "driver examples/$SCRIPT.jl"]
fmtmid(x) = string(BigFloat(real(x)))
# an upper bound: the least 7-digit decimal at least the bound (CertifiedRecords.fmt_upper); a
# midpoint or an exact value: in full, read back exactly at precision_bits (GKWData)
fmtrad(x) = fmt_upper(Upper(x))
dd = joinpath(RUN, "data")
open(joinpath(dd, "gkw_spectral_data.$SCRIPT$TAG.$HOST.tsv"), "w") do io
    foreach(l -> println(io, "# ", l), stamp)
    println(io, "# _finite columns are not computed by this driver (NaN)")
    println(io, join(["j", "lambda_mid", "lambda_rad", "circle_center", "circle_radius", "eps_K",
        "resolvent_sup_LK", "alpha", "resolvent_sup_L", "proj_err_L_LK", "proj_rad_L", "ell1_mid",
        "ell1_rad_finite", "P1_rad_L", "v_rad_finite", "v_rad_L", "ell1_sign_certified"], '\t'))
    for (j, (rp, d, (v, u, δ))) in enumerate(zip(pairs, discs, eigdata))
        # the lemma bounds P − x̂ŵ* for the exact ŵ in the ball rp.w; the files carry its midpoint
        pe = setrounding(BigFloat, RoundUp) do
            rp.proj_err + rp.nx * sqrt(sum(BallArithmetic.rad(b)^2 for b in rp.w)) + δ
        end
        vrad = setrounding(() -> 2pe / (1 - pe), BigFloat, RoundUp)
        ell1 = conj(u[1])                  # û((x−1)^0)
        sgn = abs(real(ell1)) > pe ? "YES" : "NO"
        println(io, join([j, fmtmid(rp.lambda), fmtrad(rp.lambda_err), fmtmid(d.center),
            fmtmid(d.radius), fmtrad(eps_red), fmtrad(d.resolvent_LK), fmtrad(d.alpha),
            fmtrad(d.resolvent_L), "NaN", fmtrad(pe), fmtmid(ell1), "NaN", fmtrad(pe), "NaN",
            fmtrad(vrad), sgn], '\t'))
    end
end
for (name, vec) in (("gkw_eigenvectors", e -> e[1]), ("gkw_duals", e -> conj.(e[2])))
    if !isempty(TAG) && isfile(joinpath(dd, "$name.$SCRIPT.$HOST.tsv"))
        say("# $name: the deposit of the run from scratch is kept, not written again")
        continue
    end
    open(joinpath(dd, "$name.$SCRIPT$TAG.$HOST.tsv"), "w") do io
        foreach(l -> println(io, "# ", l), stamp)
        println(io, "j\tk\tvalue")
        for (j, e) in enumerate(eigdata), (k, c) in enumerate(vec(e))
            println(io, j, '\t', k - 1, '\t', fmtmid(c))
        end
    end
end
# ||Q_N 1|| (tail_projector_one); ||Q_N|| <= 1 + Σ ||x̂_j|| ||ŵ_j|| + Σ ||P_j − x̂_j ŵ_j*||, where ŵ_j
# includes its part on Ran(I − Π_K) (rp.nw)
Q1 = tail_projector_one(pairs)
Qn = setrounding(BigFloat, RoundUp) do
    1 + sum(rp.nx * rp.nw for rp in pairs) + sum(rp.proj_err for rp in pairs)
end
open(joinpath(dd, "gkw_tail.$SCRIPT$TAG.$HOST.tsv"), "w") do io
    foreach(l -> println(io, "# ", l), stamp)
    println(io, "key\tvalue")
    for (k, v) in (("N", NEIG), ("rho", fmtmid(tail.rho)), ("M_tail", fmtrad(tail.M_tail)), ("M_A", fmtrad(M_A)),
            ("Q1_norm", fmtrad(Q1)), ("Q_norm", fmtrad(Qn)), ("K", K_RED),
            ("precision_bits", BITS_RED), ("eps_K", fmtrad(eps_big)), ("beta_K", fmtrad(beta_red)))
        println(io, k, '\t', v)
    end
end

# the cover of every circle: the samples (σ11 and σ22, certified lower bounds at the computed point
# z = c + r cis(θ) of the circle in its own precision, and thm:assembly's floor at that point) and
# the arcs tested (arc-wise lower bounds, floor and whether it passed; the accepted arcs cover the
# circle and the least floor among them is the circle's); circle = j for disc j (centre and radius
# in gkw_spectral_data), 0 for |z| = rho (gkw_tail). Float64 written in full (repr), read exactly.
open(joinpath(dd, "gkw_circle_samples.$SCRIPT$TAG.$HOST.tsv"), "w") do io
    foreach(l -> println(io, "# ", l), stamp)
    println(io, "# gamma1 <= ", repr(Float64(sc.γ1, RoundUp)), ", gamma2 <= ", repr(Float64(sc.γ2, RoundUp)))
    println(io, join(["circle", "theta", "sigma11_lo", "sigma22_lo", "floor_lo"], '\t'))
    for (id, t) in vcat([(0, ext_trace)], collect(enumerate(disc_traces)))
        for (θ, a11, a22) in t.samples
            f, ok = assembly_floor(a11, a22, sc.γ1, sc.γ2)
            println(io, join([id, repr(θ), repr(a11), repr(a22), repr(ok ? f : 0.0)], '\t'))
        end
    end
end
open(joinpath(dd, "gkw_circle_arcs.$SCRIPT$TAG.$HOST.tsv"), "w") do io
    foreach(l -> println(io, "# ", l), stamp)
    println(io, join(["circle", "theta_a", "theta_b", "depth", "sigma11_lo", "sigma22_lo", "floor_lo",
        "accepted"], '\t'))
    for (id, t) in vcat([(0, ext_trace)], collect(enumerate(disc_traces)))
        for (θa, θb, dpt, l11, l22, f, ok) in t.arcs
            println(io, join([id, repr(θa), repr(θb), dpt, repr(l11), repr(l22), repr(f),
                ok ? "YES" : "NO"], '\t'))
        end
    end
end

# ---------------------------------------------------------------------------- 6. G_n
# G_n(x) = int_0^x L^n 1 and D_n^(j0)(x) = int_0^x (L^n 1 − Σ_{j<j0} λ_j^n P_j 1) (j0 = 2:
# G_n − log2(1 + x)), from the deposit just written, read back by GKWData: partial_distribution
# at x = i/128, and expansion_error, the bound on the sup over [0, 1] of the error before rounding
const NS = vcat(0:10, [15, 20, 30, 50])
const J0S = 1:6
const XS = [i // 128 for i in 0:128]
depfile(base) = (f = "$base.$SCRIPT$TAG.$HOST.tsv"; isfile(joinpath(dd, f)) ? f : "$base.$SCRIPT.$HOST.tsv")
GD = load_spectral_data(dd; precision = BITS_RED,
    files = Dict("$b.tsv" => depfile(b) for b in ("gkw_spectral_data", "gkw_eigenvectors",
        "gkw_duals", "gkw_tail")))
FNERR = Dict((n, j0) => expansion_error(GD, n, j0) for n in NS, j0 in J0S)
say("G_n: sup_x |D_n^(j0) - F_n^(j0)| <= tail + modes  (j0 = 1: G_n; j0 = 2: G_n - log2(1 + x))")
for n in NS
    e1, e2 = FNERR[(n, 1)], FNERR[(n, 2)]
    say(@sprintf("  n = %2d: j0 = 1: %s, j0 = 2: %s  (tail %s)", n, fmtrad(e1.tail + e1.modes),
        fmtrad(e2.tail + e2.modes), fmtrad(e1.tail)))
end
t_fn = time()
cases = [(n, j0, x) for n in NS for j0 in J0S for x in XS]
FNVAL = Vector{Any}(undef, length(cases))
Threads.@threads for i in eachindex(cases)
    n, j0, x = cases[i]
    FNVAL[i] = partial_distribution(GD, n, x, j0)
end
say(@sprintf("# G_n values: %.1f s", time() - t_fn))
open(joinpath(dd, "gkw_Fn_error.$SCRIPT$TAG.$HOST.tsv"), "w") do io
    foreach(l -> println(io, "# ", l), stamp)
    println(io, "# D_n^(j0)(x) = int_0^x (L^n 1 - sum_{j<j0} lambda_j^n P_j 1); j0 = 1: G_n, j0 = 2: G_n - log2(1+x)")
    println(io, "# sup_x |D_n^(j0) - F_n^(j0)| <= err_tail + err_modes, before rounding (GKWData.expansion_error)")
    println(io, join(["n", "j0", "err_tail", "err_modes"], '\t'))
    for n in NS, j0 in J0S
        e = FNERR[(n, j0)]
        println(io, join([n, j0, fmtrad(e.tail), fmtrad(e.modes)], '\t'))
    end
end
open(joinpath(dd, "gkw_Fn_values.$SCRIPT$TAG.$HOST.tsv"), "w") do io
    foreach(l -> println(io, "# ", l), stamp)
    println(io, "# |D_n^(j0)(x) - value_mid| <= value_rad (GKWData.partial_distribution)")
    println(io, join(["n", "j0", "x", "value_mid", "value_rad"], '\t'))
    for (i, (n, j0, x)) in enumerate(cases)
        println(io, join([n, j0, string(Float64(x)), fmtmid(FNVAL[i].mid), fmtrad(FNVAL[i].rad)], '\t'))
    end
end

rows = Any[]
push!(rows, summary_row("K_red", "exact", K_RED), summary_row("eps_K_red", "upper", eps_red),
    summary_row("eps_K_red_big", "upper", eps_big),
    summary_row("beta_K_red", "upper", beta_red), summary_row("gbar", "upper", sc.gbar),
    summary_row("gamma1", "upper", sc.γ1), summary_row("gamma2", "upper", sc.γ2),
    summary_row("R_exterior", "exact", Rext), summary_row("count_outside_R", "count", cnt_ext),
    summary_row("M_tail", "upper", tail.M_tail),
    summary_row("M_A", "upper", M_A), summary_row("Q1_norm", "upper", Q1))
for n in NS, j0 in (1, 2)
    e = FNERR[(n, j0)]
    push!(rows, summary_row("Fn_sup_err_n$(n)_j0$(j0)", "upper",
        setrounding(() -> e.tail + e.modes, BigFloat, RoundUp)))
end
for (j, rp) in enumerate(pairs)
    push!(rows, summary_row("lambda_$(j)_mid", "exact", real(BigFloat(real(rp.lambda)))),
        summary_row("lambda_$(j)_rad", "upper", rp.lambda_err),
        summary_row("proj_$(j)_rad", "upper", rp.proj_err))
end
rec = joinpath(dd, "$SCRIPT.summary$TAG.$HOST.tsv")
isfile(rec) && rm(rec)
open_record(rec, header * @sprintf("# wall clock %.1f s\n", time() - T0), SUMMARY_COLUMNS;
    dataverse_safe = false)
foreach(r -> append_record(rec, r), rows)
say("record: $rec")
say("environment: ", save_environment(rec))   # the Manifest of this run, beside the record
say(@sprintf("# wall clock %.1f s", time() - T0))
close(LOG)
