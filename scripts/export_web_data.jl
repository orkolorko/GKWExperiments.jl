# Export a low-precision (Float64) copy of the certified spectral data for the
# interactive "Explore online" documentation page (docs/src/explore.md).
#
# The page is exploratory: it evaluates
#     F_n(x) = ∫_0^x L^n 1 = Σ_{j≤N} λ_j^n ℓ_j(1) ∫_0^x v_j + remainder
# in double precision in the browser.  Nothing here is certified; the
# certified values are in data/ and in the Dataverse deposit.
#
# Output, in data/web/ (copied into the docs by docs/make.jl):
#   eigenvalues.tsv     j, lambda, lambda_radius, ell1, ell1_radius, circle_radius
#   eigenfunctions.tsv  k, v_1, …, v_N: coefficients of v_j in the basis (x-1)^k
#   duals.tsv           k, u_1, …, u_N: u_{j,k} = ℓ_j((x-1)^k), same truncation
#   tail.tsv            key/value: tail bound ‖R_N(n)1‖ ≤ prefactor · rho^(n+1)
# Every file is tab separated, with '#' comment lines before the header row; the
# names are the ones docs/src/assets/explore.js fetches, and the comment lines
# name the run, its host, the deposit files and this script's commit.
#
# Usage:  julia +1.12 --project=. scripts/export_web_data.jl [run directory under GKW_Data]
# (default gkw_spectrum.K2048.N100.nighthawk). The deposit is read through
# GKWData, preferring the files of a continue or recertify run.

using Printf

const ROOT = normpath(joinpath(@__DIR__, ".."))
fmt(x) = @sprintf("%.17g", Float64(x))
# Radii can be below floatmin(Float64), so they are written from BigFloat as text.
fmtr(x) = @sprintf("%.3e", BigFloat(x))

"""
    write_web_data(dir; lambda, lambda_radius, ell1, ell1_radius, circle_radius, V, U, tail,
                   source, kmax)

`V[k+1, j]` is the coefficient of `(x-1)^k` in `v_j`, `U[k+1, j] = ℓ_j((x-1)^k)`; both are
written for `k = 0..kmax`. `tail` is a vector of `key => value` pairs. `source` is a vector of
strings written as comments.
"""
function write_web_data(dir; lambda, lambda_radius, ell1, ell1_radius, circle_radius, V, U, tail,
                        source::Vector{String}, kmax::Int)
    mkpath(dir)
    N = length(lambda)
    header(io, lines) = foreach(l -> println(io, "# ", l), lines)

    open(joinpath(dir, "eigenvalues.tsv"), "w") do io
        header(io, vcat(source, ["Float64 midpoints; radii (3 digits, rounded) are certified radii, which may be below the Float64 range:",
                                 "lambda_radius >= |lambda_j - lambda|, ell1_radius >= ||P_j 1 - ell1 v_j||_{H^2} (P1_rad_L), circle_radius: the isolation circle."]))
        println(io, join(["j", "lambda", "lambda_radius", "ell1", "ell1_radius", "circle_radius"], '\t'))
        for j in 1:N
            println(io, join([string(j), fmt(lambda[j]), fmtr(lambda_radius[j]),
                              fmt(ell1[j]), fmtr(ell1_radius[j]), fmtr(circle_radius[j])], '\t'))
        end
    end

    K = min(kmax, size(V, 1) - 1, size(U, 1) - 1)
    open(joinpath(dir, "eigenfunctions.tsv"), "w") do io
        header(io, vcat(source, ["Coefficients of v_j in the basis (x-1)^k, k = 0..$K, rounded to Float64.",
                                 "v_j has norm 1 in the coefficients, v_j(1) > 0; ell1 refers to this normalisation."]))
        println(io, join(vcat(["k"], ["v_$j" for j in 1:N]), '\t'))
        for k in 0:K
            println(io, join(vcat([string(k)], [fmt(V[k+1, j]) for j in 1:N]), '\t'))
        end
    end

    open(joinpath(dir, "duals.tsv"), "w") do io
        header(io, vcat(source, ["u_{j,k} = ell_j((x-1)^k), k = 0..$K, rounded to Float64; ell_j(v_j) = 1."]))
        println(io, join(vcat(["k"], ["u_$j" for j in 1:N]), '\t'))
        for k in 0:K
            println(io, join(vcat([string(k)], [fmt(U[k+1, j]) for j in 1:N]), '\t'))
        end
    end

    open(joinpath(dir, "tail.tsv"), "w") do io
        header(io, vcat(source, ["||L^n Q_N 1||_{H^2} <= prefactor * rho^(n+1) (prop:tail-one-space, GKWData.tail_bound); sup-norm error of F_n <= sqrt(pi) times that."]))
        println(io, "key\tvalue")
        for (k, v) in tail
            # a value below the Float64 range (eps_K) is written from BigFloat, like the radii
            println(io, k, '\t', v isa Integer ? string(v) :
                abs(BigFloat(v)) < floatmin(Float64) && !iszero(v) ? fmtr(v) : fmt(v))
        end
    end
    return dir
end

# ---------------------------------------------------------------------------
# Reading a run of examples/gkw_spectrum.jl through GKWData
# ---------------------------------------------------------------------------

using GKWExperiments

function main(run::AbstractString = "gkw_spectrum.K2048.N100.nighthawk")
    dd = joinpath(homedir(), "ResearchData", "GKW_Data", run, "data")
    host = split(run, '.')[end]
    tailfile = joinpath(dd, "gkw_tail.gkw_spectrum.$host.tsv")
    bits = parse(Int, only(split(l, '\t')[2] for l in eachline(tailfile)
        if startswith(l, "precision_bits")))
    setprecision(BigFloat, bits)
    function pick(b)
        for tag in (".continue", ".recertify", "")
            f = "$b.gkw_spectrum$tag.$host.tsv"
            isfile(joinpath(dd, f)) && return f
        end
        error("$b: no file in $dd")
    end
    files = Dict("$b.tsv" => pick(b) for b in ("gkw_spectral_data", "gkw_eigenvectors",
        "gkw_duals", "gkw_tail"))
    d = load_spectral_data(dd; precision = bits, files)
    # the coefficients of every v_j beyond kmax are below 1e-18 of the largest
    vmax = maximum(abs, d.V)
    kmax = findlast(k -> maximum(abs, view(d.V, k + 1, :)) >= vmax * big(1e-18), 0:(size(d.V, 1) - 1)) - 1
    pref = GKWExperiments.GKWData.tail_constant(d, GKWExperiments.GKWData.density_data(d, nothing))
    tail = ["N" => length(d.lambda), "rho" => d.rho, "prefactor" => pref, "M_A" => d.M_A,
            "Q1_norm" => d.Q1_norm, "beta_K" => d.beta_K, "eps_K" => d.eps_K]
    commit = readchomp(`git -C $ROOT rev-parse --short HEAD`)
    source = ["Generated by scripts/export_web_data.jl from GKWExperiments.jl $commit on $(gethostname()).",
              "Run $run: " * join(sort(collect(values(files))), ", ") * ".",
              "Low-precision copy for the interactive documentation page. Not certified."]
    write_web_data(joinpath(ROOT, "data", "web"); lambda = d.lambda, lambda_radius = d.lambda_radius,
        ell1 = d.ell, ell1_radius = d.P1_radius, circle_radius = d.circle_radius, V = d.V, U = d.U,
        tail, source, kmax)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
