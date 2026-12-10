# Floating-point ESTIMATE (not a certificate) of the far block of the reverse Ritz splitting
# for the GKW matrix A_K, to decide whether the Schur route can be replaced by a Float64
# frame refined in BigFloat plus a BigFloat two-block certificate (CertifiedPseudospectra,
# thm:assembly: sigma11*sigma22 > gamma1*gamma2, sigma22 >= |z| - ||G22||).
#
# For frames Q = orth([V_50, leading singular vectors of the far block, ks per side]) it prints
# ||G22||, ||G22^m||^(1/m), gamma1 = ||Q* A (I-QQ*)||, gamma2 = ||(I-QQ*) A Q|| against |lambda_50|.
# All quantities are BigFloat midpoint computations, labelled as estimates.
#
#   julia +1.12 --project=. -t 8 scripts/farblock_estimate.jl [K] [bits]

using GKWExperiments, ArbNumerics, LinearAlgebra, GenericLinearAlgebra, Printf, Dates

const SCRIPT = splitext(basename(@__FILE__))[1]
K    = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 256
bits = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 512
host = gethostname()
outdir = joinpath(homedir(), "ResearchData", "GKW_Data", "farblock_estimate", "data")
mkpath(outdir)
logpath = joinpath(outdir, "$SCRIPT.K$(K).b$(bits).$host.log")
io = open(logpath, "w")
commit = readchomp(`git -C $(pkgdir(GKWExperiments)) rev-parse HEAD`)
dirty = !isempty(readchomp(`git -C $(pkgdir(GKWExperiments)) status --porcelain`))
say(args...) = (println(io, args...); println(args...); flush(io))
say("# $SCRIPT.jl  commit $commit$(dirty ? " (dirty)" : "")  host $host  ",
    "threads $(Threads.nthreads())  BLAS $(BLAS.get_num_threads())  $(now())")
say("# K = $K, precision = $bits bits; ESTIMATE in BigFloat midpoints, not certified")

setprecision(ArbFloat, bits); setprecision(BigFloat, bits)
t0 = time()
M = gkw_matrix_direct_fast(ArbComplex(1.0, 0.0); K = K, threaded = true)
A = [BigFloat(ArbNumerics.midpoint(real(M[i, j]))) for i in axes(M, 1), j in axes(M, 2)]
say(@sprintf("# matrix assembled in %.1f s", time() - t0))

t0 = time()
F = eigen(A)
p = sortperm(abs.(F.values); rev = true)
λ = F.values[p]; V = F.vectors[:, p]
say(@sprintf("# eigen in %.1f s; |lambda_50| = %.4e, |lambda_51| = %.4e",
             time() - t0, Float64(abs(λ[50])), Float64(abs(λ[51]))))

orth(X) = Matrix(qr(X).Q)[:, 1:size(X, 2)]
opnorm2(X) = maximum(svdvals(X))

n = size(A, 1)
V50 = orth(real.(V[:, 1:50]))
say("ks  dimQ  ||G22||  ||G22^2||^(1/2)  ||G22^4||^(1/4)  ||G22^8||^(1/8)  gamma1  gamma2  gamma1*gamma2  seconds")
for ks in (0, 10, 25, 50)
    t0 = time()
    Q = V50
    if ks > 0
        P = I - Q * Q'
        S = svd(P * A * P)
        Q = orth(hcat(V50, S.U[:, 1:ks], S.V[:, 1:ks]))
    end
    P = I - Q * Q'
    G22 = P * A * P
    g = [opnorm2(G22^m)^(1 / m) for m in (1, 2, 4, 8)]
    γ1 = opnorm2(Q' * A * P); γ2 = opnorm2(P * A * Q)
    say(@sprintf("%2d  %4d  %.3e  %.3e  %.3e  %.3e  %.3e  %.3e  %.3e  %.1f", ks, size(Q, 2),
                 Float64.(g)..., Float64(γ1), Float64(γ2), Float64(γ1 * γ2), time() - t0))
end
close(io)
