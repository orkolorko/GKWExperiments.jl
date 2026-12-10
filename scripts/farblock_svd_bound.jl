# Rigorous upper bound on the far block of the reverse Ritz splitting of the GKW matrix A_K,
# for the frame Q of the m leading eigenvectors (default 50) (orthonormalised in BigFloat):
#
#   gbar  >= || (I - QQ*) A_K (I - QQ*) ||_2   by one rigorous SVD (BallArithmetic.svd_bound_L2_opnorm)
#   gamma2 >= || (I - QQ*) A_K Q ||_2,  gamma1 >= || Q* A_K (I - QQ*) ||_2   (same routine)
#
# A_K is the Arb matrix converted to a BigFloat BallMatrix with its radii; Q is a point matrix
# computed in floating point, and P = I - QQ* is formed in ball arithmetic, so the bounds hold for
# the Q actually used. Q is not exactly orthonormal; ||Q*Q - I|| is bounded and printed, since the
# two-block theorem for an almost-orthonormal frame (CertifiedPseudospectra, couplings.jl) needs it.
#
#   julia +1.12 --project=. -t 16 scripts/farblock_svd_bound.jl [K] [bits] [m]

using GKWExperiments, ArbNumerics, BallArithmetic, LinearAlgebra, GenericLinearAlgebra, Printf, Dates

const SCRIPT = splitext(basename(@__FILE__))[1]
K    = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 256
bits = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 512
m    = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 50     # frame: the m leading eigenvectors
host = gethostname()
outdir = joinpath(homedir(), "ResearchData", "GKW_Data", "farblock_estimate", "data")
mkpath(outdir)
io = open(joinpath(outdir, "$SCRIPT.K$(K).b$(bits).m$(m).$host.log"), "w")
commit = readchomp(`git -C $(pkgdir(GKWExperiments)) rev-parse HEAD`)
dirty = !isempty(readchomp(`git -C $(pkgdir(GKWExperiments)) status --porcelain`))
say(args...) = (println(io, args...); println(args...); flush(io))
say("# $SCRIPT.jl  commit $commit$(dirty ? " (dirty)" : "")  host $host  ",
    "threads $(Threads.nthreads())  BLAS $(BLAS.get_num_threads())  $(now())")
tstart = time()

setprecision(ArbFloat, bits); setprecision(BigFloat, bits)
M = gkw_matrix_direct_fast(ArbComplex(1.0, 0.0); K = K, threaded = true)
Ab = BallMatrix(BigFloat, M)
say(@sprintf("# K = %d, %d bits; max radius of A_K = %.3e", K, bits, Float64(maximum(abs.(BallArithmetic.rad(Ab))))))

A = real.(BallArithmetic.mid(Ab))
F = eigen(A)
p = sortperm(abs.(F.values); rev = true)
say(@sprintf("# frame of %d eigenvectors; |lambda_50| ~ %.6e, |lambda_%d| ~ %.6e, |lambda_%d| ~ %.6e (floating point)",
             m, Float64(abs(F.values[p[50]])), m, Float64(abs(F.values[p[m]])), m + 1, Float64(abs(F.values[p[m+1]]))))
Q = Matrix(qr(real.(F.vectors[:, p[1:m]])).Q)[:, 1:m]

Qb = BallMatrix(Q)
n = size(A, 1)
Pb = BallMatrix(Matrix{BigFloat}(I, n, n)) - Qb * Qb'
orthdef = upper_bound_L2_opnorm(Qb' * Qb - BallMatrix(Matrix{BigFloat}(I, m, m)))
t0 = time(); gbar = svd_bound_L2_opnorm(Pb * Ab * Pb); tg = time() - t0
γ2 = svd_bound_L2_opnorm(Pb * Ab * Qb)
γ1 = svd_bound_L2_opnorm(Qb' * Ab * Pb)
say(@sprintf("||Q*Q - I|| <= %.3e", Float64(orthdef)))
say(@sprintf("gbar   >= ||G22|| : %.6e   (rigorous SVD, %.1f s)", Float64(gbar), tg))
say(@sprintf("gamma1 >= ||G12|| : %.6e", Float64(γ1)))
say(@sprintf("gamma2 >= ||G21|| : %.6e", Float64(γ2)))

# The same far block without an n^3 BigFloat product: G22 = A - Q(Q*A) - (AQ)Q* + Q(Q*AQ)Q*
# in BigFloat balls (n^2 m operations), converted outward to Float64 balls, then one rigorous
# SVD in Float64. The entries of G22 are small but Float64 keeps their relative accuracy.
t0 = time()
QA = Qb' * Ab; AQ = Ab * Qb; G11 = QA * Qb
G22b = Ab - Qb * QA - AQ * Qb' + Qb * G11 * Qb'
tform = time() - t0
t0 = time()
gbar64 = svd_bound_L2_opnorm(GKWExperiments.bigfloat_ball_to_float64_ball(G22b))
say(@sprintf("gbar64 >= ||G22|| : %.6e   (low-rank form %.1f s, Float64 rigorous SVD %.1f s)",
             Float64(gbar64), tform, time() - t0))
say(@sprintf("# wall clock %.1f s", time() - tstart))
close(io)
