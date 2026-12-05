# The reverse Ritz route for the GKW matrix A_K (Isaia's algorithm, under test):
#
#   1. a frame Q in Float64 from CertifiedPseudospectra's `two_sided_frame` (eigendirections of
#      modulus > R plus ks leading right and left Ritz singular vectors);
#   2. refinement of Q in BigFloat by block subspace iteration, Q <- orth(A_K Q), N steps
#      (this refinement is a choice made here, not part of the algorithm as stated);
#   3. after each stage, rigorous upper bounds (BallArithmetic.svd_bound_L2_opnorm, A_K as a
#      BigFloat BallMatrix with its Arb radii, P = I - QQ* in ball arithmetic) on
#      ||G22|| = ||P A_K P||, ||G12|| = ||Q* A_K P||, ||G21|| = ||P A_K Q|| and ||Q*Q - I||.
#
# Also printed: floating-point estimates (BigFloat) of the singular values of A_K, the
# approximation numbers whose decay the route relies on.
#
# checked: CertifiedPseudospectra.two_sided_frame (src/frame.jl) -- used as is for step 1; no
#   frame construction is written here. The BigFloat refinement of step 2 is not in BallArithmetic
#   0.4.1 (refine_schur_decomposition needs a full n x n Schur basis) nor in CertifiedPseudospectra
#   0.1, whose frame and splitting routines are Float64-typed.
#
#   julia +1.12 --project=. -t 16 scripts/reverse_ritz_frame.jl [K] [bits] [ks] [R]

using GKWExperiments, ArbNumerics, BallArithmetic, CertifiedPseudospectra
using LinearAlgebra, GenericLinearAlgebra, Printf, Dates

const SCRIPT = splitext(basename(@__FILE__))[1]
K    = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 256
bits = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 512
ks   = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 20
R    = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 1e-13
host = gethostname()
outdir = joinpath(homedir(), "ResearchData", "GKW_Data", "farblock_estimate", "data")
mkpath(outdir)
io = open(joinpath(outdir, "$SCRIPT.K$(K).b$(bits).ks$(ks).R$(R).$host.log"), "w")
commit = readchomp(`git -C $(pkgdir(GKWExperiments)) rev-parse HEAD`)
dirty = !isempty(readchomp(`git -C $(pkgdir(GKWExperiments)) status --porcelain`))
say(args...) = (println(io, args...); println(args...); flush(io))
say("# $SCRIPT.jl  commit $commit$(dirty ? " (dirty)" : "")  host $host  ",
    "threads $(Threads.nthreads())  BLAS $(BLAS.get_num_threads())  $(now())")
tstart = time()

setprecision(ArbFloat, bits); setprecision(BigFloat, bits)
M = gkw_matrix_direct_fast(ArbComplex(1.0, 0.0); K = K, threaded = true)
Ab = BallMatrix(BigFloat, M)
A = real.(BallArithmetic.mid(Ab))
n = size(A, 1)
say(@sprintf("# K = %d, %d bits, ks = %d, R = %.1e; max radius of A_K = %.3e",
             K, bits, ks, R, Float64(maximum(abs.(BallArithmetic.rad(Ab))))))

σ = svdvals(A)
say("# singular values of A_K (BigFloat estimate): ",
    join([@sprintf("s%d=%.2e", i, Float64(σ[i])) for i in (1, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80) if i <= n], " "))
λ = sort(abs.(eigvals(A)); rev = true)
say("# |eigenvalues| of A_K (BigFloat estimate): ",
    join([@sprintf("l%d=%.2e", i, Float64(λ[i])) for i in (1, 8, 16, 24, 32, 40, 48, 50, 56, 64, 72, 80) if i <= n], " "))

# 1. Float64 frame
A64 = Float64.(A)
Q64, info = two_sided_frame(x -> A64 * x, x -> A64' * x, n, R; ks = ks, droptol = 1e-14)
say(@sprintf("# Float64 frame: %d eigendirections of modulus > %.1e, ks = %d, dim Q = %d",
             info.neig, R, info.ks, info.dimQ))

function bounds(Q)
    m = size(Q, 2)
    Qb = BallMatrix(Q)
    Pb = BallMatrix(Matrix{BigFloat}(I, n, n)) - Qb * Qb'
    od = upper_bound_L2_opnorm(Qb' * Qb - BallMatrix(Matrix{BigFloat}(I, m, m)))
    g = svd_bound_L2_opnorm(Pb * Ab * Pb)
    γ1 = svd_bound_L2_opnorm(Qb' * Ab * Pb)
    γ2 = svd_bound_L2_opnorm(Pb * Ab * Qb)
    return od, g, γ1, γ2
end

say("stage  N  dimQ  ||Q*Q-I||<=  ||G22||<=  ||G12||<=  ||G21||<=  seconds")
Q = Matrix{BigFloat}(Q64)
Q = Matrix(qr(Q).Q)[:, 1:size(Q, 2)]
Nprev = 0
for N in (0, 10, 20, 40, 80, 160)
    for _ in 1:(N - Nprev)
        global Q = Matrix(qr(A * Q).Q)[:, 1:size(Q, 2)]
    end
    global Nprev = N
    t0 = time()
    od, g, γ1, γ2 = bounds(Q)
    say(@sprintf("refine %3d  %3d  %.3e  %.3e  %.3e  %.3e  %.1f", N, size(Q, 2), Float64(od),
                 Float64(g), Float64(γ1), Float64(γ2), time() - t0))
end
say(@sprintf("# wall clock %.1f s", time() - tstart))
close(io)
