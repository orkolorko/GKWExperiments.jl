# A test of the disc certificates of a finished run of gkw_spectrum.jl: at a point z of the circle
# Γ_j, how far is the certified floor of σ_min(A_K − z) on Γ_j (the disc stage, resolvent_AK =
# 1/floor) from σ_min(A_K − z) itself, and is the singular pair for σ_min the eigenpair (x̂_j, ŵ_j)?
#
# For each j in GKW_TEST_J (default "30 100") and each of the two real points of Γ_j, z = c_j ∓ r_j:
# - an LU of the midpoint of A_K − z at the run's precision, and inverse iteration on
#   (A − z)^{-1}(A − z)^{-T}, from a fixed start, until σ settles to 1e-20 relative (an estimate, no
#   bound): right singular vector v, left u = (A − z)v/‖(A − z)v‖;
# - a certified upper bound σ_min(M − z) ≤ ‖(M − z)v‖/‖v‖ for every M in the ball A_K, in ball
#   arithmetic (the bound of CertifiedPseudospectra.sigma_min_upper, with v from the iteration);
# - |<v, x̂_j>| and |<u, ŵ_j>|/‖ŵ_j‖, with x̂_j, ŵ_j the deposited eigenvector and dual.
# Nothing here enters a certificate: σ_upper and the floor bracket σ_min at z, the rest is estimate.
#
# checked: sigma_min_upper (CertifiedPseudospectra), svdbox and rigorous_svd (BallArithmetic) --
# all three start from a full SVD of the 2049 x 2049 midpoint (svd_bigfloat, GenericLinearAlgebra)
# at 1024 bits; one LU and inverse iteration give the singular pair for sigma_min at a fraction of
# that, and the certified upper bound below is sigma_min_upper's, with the vector from the
# iteration (any nonzero v gives a valid bound).
#
#   julia +1.12 --project=. -t 4 examples/gkw_sigma_min_test.jl <run directory name under GKW_Data>
#
# Output: <run>/data/gkw_sigma_min_test.<host>.tsv and <run>/gkw_sigma_min_test.<host>.log

using GKWExperiments, BallArithmetic, CertifiedRecords
using LinearAlgebra, Printf, Serialization, Dates

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const T0 = time()
length(ARGS) == 1 || error("usage: $SCRIPT.jl <run directory name under GKW_Data>")
const RUN = joinpath(homedir(), "ResearchData", "GKW_Data", ARGS[1])
const JS = parse.(Int, split(get(ENV, "GKW_TEST_J", "30 100")))
const DD = joinpath(RUN, "data")
scratchfile(prefix) = joinpath(DD, only(filter(f -> startswith(f, prefix) &&
    !occursin("continue", f) && !occursin("recertify", f), readdir(DD))))

# precision_bits from the run's tail file
const BITS = parse(Int, only(split(l, '\t')[2] for l in eachline(scratchfile("gkw_tail.gkw_spectrum."))
    if startswith(l, "precision_bits")))
setprecision(BigFloat, BITS)

const LOG = open(joinpath(RUN, "$SCRIPT.$HOST.log"), "w")
say(args...) = (println(LOG, args...); println(args...); flush(LOG); flush(stdout))
header = run_header(GKWExperiments, "examples/$SCRIPT.jl"; run = ARGS[1], J = join(JS, " "),
    BITS)
say(header)

Ab = deserialize(joinpath(RUN, "bulk", "assemble.jls"))
discs = deserialize(joinpath(RUN, "bulk", "discs.jls"))
const NN = size(Ab, 1)
Am = Matrix{BigFloat}(BallArithmetic.mid(Ab))

# the deposited x̂_j (unit) and the dual û_j (û_j(x̂_j) = 1), as vectors of coefficients
rows(f) = [split(l, '\t') for l in eachline(f) if !startswith(l, "#")][2:end]
pc(s) = (s = replace(s, " " => ""); occursin("im", s) ? parse(Complex{BigFloat}, s) :
    Complex{BigFloat}(parse(BigFloat, s)))
function deposit(name, j)
    v = zeros(Complex{BigFloat}, NN)
    for r in rows(scratchfile("$name.gkw_spectrum."))
        parse(Int, r[1]) == j && (v[parse(Int, r[2]) + 1] = pc(r[3]))
    end
    return v
end

function test_point(j, z)
    t = time()
    F = lu(Am - z * I)
    v = ones(BigFloat, NN) / sqrt(BigFloat(NN))
    σ = BigFloat(Inf); it = 0
    while it < 50
        it += 1
        y = F \ (transpose(F) \ v)
        σnew = 1 / sqrt(norm(y))
        v = y / norm(y)
        done = abs(σnew - σ) <= σnew * BigFloat(1e-20)
        σ = σnew
        done && break
    end
    Bv = Am * v - z * v
    u = Bv / norm(Bv)
    # certified: ‖(M − z)v‖ ≤ upper_bound_L2_opnorm of the ball product, ‖v‖ rounded down
    vb = BallMatrix(reshape(v, NN, 1))
    num = upper_bound_L2_opnorm(Ab * vb - Ball(z, zero(BigFloat)) * vb)
    den = setrounding(() -> sqrt(sum(abs2, v)), BigFloat, RoundDown)
    σup = setrounding(() -> BigFloat(num) / den, BigFloat, RoundUp)
    x = deposit("gkw_eigenvectors", j); w = deposit("gkw_duals", j)
    ov = abs(dot(x, v)) / norm(x)
    ow = abs(dot(conj.(w), u)) / norm(w)
    return (; j, z, σ, σup, it, ov, ow, κ = norm(w), secs = time() - t)
end

cases = [(j, BigFloat(discs[j].center) + s * BigFloat(discs[j].radius)) for j in JS for s in (-1, 1)]
res = Vector{Any}(undef, length(cases))
Threads.@threads for i in eachindex(cases)
    res[i] = test_point(cases[i]...)
    r = res[i]
    say(@sprintf("j = %d, z = %+.6e: σ ≈ %.6e (%d iterations), σ ≤ %.6e, floor %.6e, %.0f s",
        r.j, Float64(r.z), Float64(r.σ), r.it, Float64(r.σup), discs[r.j].floor, r.secs))
end

out = joinpath(DD, "$SCRIPT.$HOST.tsv")
open(out, "w") do io
    for l in split(header, '\n'); isempty(l) || println(io, startswith(l, "#") ? l : "# " * l); end
    println(io, @sprintf("# wall clock %.1f s, %d Julia threads, %d BLAS threads", time() - T0,
        Threads.nthreads(), BLAS.get_num_threads()))
    println(io, "# floor: the run's certified lower bound of sigma_min(A_K - z) on the whole circle;",
        " sigma_upper: certified upper bound at z; sigma_est: inverse iteration (estimate)")
    println(io, "# r_over_kappa = r_j/||w_j||; overlap_v_x = |<v,x_j>|/||x_j||; overlap_u_w = |<u,w_j>|/||w_j||")
    println(io, join(["j", "z", "circle_radius", "floor", "sigma_upper", "sigma_est", "iterations",
        "r_over_kappa", "overlap_v_x", "overlap_u_w", "seconds"], '\t'))
    for r in res
        d = discs[r.j]
        println(io, join([r.j, @sprintf("%.16e", Float64(r.z)), @sprintf("%.16e", Float64(d.radius)),
            @sprintf("%.6e", d.floor), fmt_upper(Upper(r.σup)), @sprintf("%.6e", Float64(r.σ)), r.it,
            @sprintf("%.6e", Float64(BigFloat(d.radius) / r.κ)), @sprintf("%.6f", Float64(r.ov)),
            @sprintf("%.6f", Float64(r.ow)), @sprintf("%.1f", r.secs)], '\t'))
    end
end
say("record: $out, wall clock $(round(time() - T0; digits = 1)) s")
