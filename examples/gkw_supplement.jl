# The tables, figures and worked examples of the supplementary material of the Gauss paper,
# from the certified data of the deposit (schema gkw-certified/2) read by GKWData.
#
#   julia +1.12 --project=. -t 16 examples/gkw_supplement.jl [deposit_dir]
#
# deposit_dir defaults to ~/ResearchData/GKW_Data/dataverse_HKM3Y2.v2 (the files of the
# Dataverse version). Output: ~/ResearchData/GKW_Data/gkw_supplement.<host>/, with data/ (the
# LaTeX fragments sup_*.tex) and images/ (the figures), copied into the paper by
# GKW1/supplement/refresh.sh.
#
# Every number printed with fewer digits than it is held with is written as an enclosure that
# contains the certified one: the radius of the data plus the distance to the printed midpoint,
# rounded up.

ENV["GKSwstype"] = "100"
using GKWExperiments, Printf, Dates
using GKWExperiments.GKWData
using Plots
gr()

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const SRC = get(ARGS, 1, joinpath(homedir(), "ResearchData", "GKW_Data", "dataverse_HKM3Y2.v2"))
const OUT = joinpath(homedir(), "ResearchData", "GKW_Data", "$SCRIPT.$HOST")
const DATA = joinpath(OUT, "data"); const IMG = joinpath(OUT, "images")
mkpath(DATA); mkpath(IMG)
const COMMIT = readchomp(`git -C $(pkgdir(GKWExperiments)) rev-parse --short HEAD`)
const DIRTY = !isempty(readchomp(`git -C $(pkgdir(GKWExperiments)) status --porcelain`))
const T0 = time()
stamp(io) = println(io, "% written by examples/$SCRIPT.jl, GKWExperiments $COMMIT",
    DIRTY ? " (dirty)" : "", ", on $HOST, $(now()), from $SRC")

d = load_spectral_data(SRC; precision = 2048)
N = length(d.lambda)

# ---------------------------------------------------------------------------- display
# x printed with `sig` significant digits: the printed decimal p and a radius r ≥ |x − p| + rad
function shown(x::BigFloat, rad::BigFloat, sig::Int)
    s = @sprintf("%.*e", sig - 1, x)
    p = parse(BigFloat, s)
    r = setrounding(() -> rad + abs(x - p), BigFloat, RoundUp)
    return s, r
end
fmtrad(r) = @sprintf("%.1e", Float64(r, RoundUp))
function tex_sci(s::AbstractString)              # "1.234e-05" -> "1.234\times10^{-5}"
    m, e = split(s, 'e')
    ei = parse(Int, e)
    ei == 0 ? m : "$m\\times 10^{$ei}"
end

# ---------------------------------------------------------------------------- eigenvalues
open(joinpath(DATA, "sup_eigenvalues.tex"), "w") do io
    stamp(io)
    println(io, "\\begin{longtable}{r l l}")
    println(io, "\\toprule \$j\$ & \$\\hat\\lambda_j\$ (40 significant digits) & radius \\\\ \\midrule \\endhead")
    for j in 1:N
        s, r = shown(d.lambda[j], d.lambda_radius[j], 40)
        println(io, j, " & \$", tex_sci(s), "\$ & \$", tex_sci(fmtrad(r)), "\$ \\\\")
    end
    println(io, "\\bottomrule \\end{longtable}")
end

# ---------------------------------------------------------------------------- F_n by modes
# F_n(x) = log2(1+x) + Σ_{2≤j≤J} c_{n,j} ∫_0^x v̂_j + E, c_{n,j} the printed value of
# λ̂_j^n ℓ̂_j(1), with
# sup_{[0,1]} |E| ≤ (errors of the modes j ≥ 2 and the tail, expansion_error(d, n, 2))
#                 + Σ_{j>J} √π (|λ̂_j| + r_j)^n (|ℓ̂_j(1)| + e_j)        (dropped modes)
#                 + √π Σ_{j≤J} |λ̂_j^n ℓ̂_j(1) − c_{n,j}|                 (printing)
# since ‖∫_0^x g‖_∞ ≤ √π ‖g‖_{H²(D_1)} and ‖P_j 1‖ ≤ |ℓ̂_j(1)| ‖v̂_j‖ + e_j, ‖v̂_j‖ = 1.
const TARGET = big(10)^-30
const SIG = 34                                      # digits of the printed coefficients
sqrtpi_up = setrounding(() -> sqrt(big(π)), BigFloat, RoundUp)
fn_rows = []
for n in 1:10
    ee = expansion_error(d, n, 2)
    base = setrounding(() -> ee.tail + ee.modes, BigFloat, RoundUp)
    dropped(J) = setrounding(BigFloat, RoundUp) do
        sum((sqrtpi_up * (abs(d.lambda[j]) + d.lambda_radius[j])^n *
             (abs(d.ell[j]) + d.P1_radius[j]) for j in (J + 1):N); init = big(0))
    end
    J = findfirst(J -> base + dropped(J) <= TARGET / 2, 1:N)
    J === nothing && (J = N)
    c = [d.lambda[j]^n * d.ell[j] for j in 2:J]
    # the coefficients are printed to SIG digits; the printed ones are those of the stated
    # expansion, so their rounding enters E: √π Σ_j |c_j − printed_j| (‖∫_0^x v̂_j‖_∞ ≤ √π)
    printed = [@sprintf("%.*e", SIG - 1, cj) for cj in c]
    prt = setrounding(BigFloat, RoundUp) do
        sqrtpi_up * sum((abs(c[i] - parse(BigFloat, printed[i])) for i in eachindex(c)); init = big(0))
    end
    E = setrounding(() -> base + dropped(J) + prt, BigFloat, RoundUp)
    push!(fn_rows, (; n, J, E, c = printed, base))
end
open(joinpath(DATA, "sup_Fn.tex"), "w") do io
    stamp(io)
    println(io, "\\begin{longtable}{r r l}")
    println(io, "\\toprule \$n\$ & \$J_n\$ & \$\\sup_{[0,1]}|E_n|\\le\$ \\\\ \\midrule \\endhead")
    for r in fn_rows
        println(io, r.n, " & ", r.J, " & \$", tex_sci(fmtrad(r.E)), "\$ \\\\")
    end
    println(io, "\\bottomrule \\end{longtable}")
    for r in fn_rows
        println(io, "\\paragraph{\$n = $(r.n)\$.} \$J_{$(r.n)} = $(r.J)\$; the coefficients ",
            "\$c_{$(r.n),j}\$, \$\\hat\\lambda_j^{$(r.n)}\\hat\\ell_j(\\mathbf 1)\$ rounded to $SIG digits (the rounding is included in \$E_{$(r.n)}\$):")
        println(io, "\\begin{center}\\small\\begin{tabular}{r l r l}")
        cells = [(j + 1, r.c[j]) for j in eachindex(r.c)]
        for k in 1:2:length(cells)
            a = cells[k]; b = k + 1 <= length(cells) ? cells[k + 1] : nothing
            print(io, a[1], " & \$", tex_sci(a[2]), "\$")
            b === nothing ? println(io, " & & \\\\") : println(io, " & ", b[1], " & \$", tex_sci(b[2]), "\$ \\\\")
        end
        println(io, "\\end{tabular}\\end{center}")
    end
end

# ---------------------------------------------------------------------------- figures
xs = range(0, 1; length = 401)
for (g, js) in enumerate((1:5, 6:10, 11:15, 16:20))
    p = plot(; xlabel = "x", ylabel = "normalised", legend = :outertopright, size = (800, 450))
    q = plot(; xlabel = "x", legend = :outertopright, size = (800, 450))
    for j in js
        v = [Float64(eigenfunction(d, j, x).mid) for x in xs]
        plot!(p, xs, v ./ maximum(abs, v); label = "v̂_$j / max|v̂_$j|")
        plot!(q, xs, Float64(d.ell[j]) .* v; label = "ℓ̂_$j(1) v̂_$j")
    end
    savefig(p, joinpath(IMG, "eigenfunctions_$(first(js))_$(last(js)).pdf"))
    savefig(q, joinpath(IMG, "P1_$(first(js))_$(last(js)).pdf"))
end

# the H²(D_1) Riesz representers of the duals, u_j(x) = Σ_{k≤K} û_j((x−1)^k)(x−1)^k, truncated at
# K (the part of the dual beyond K is not in the deposit), on [0.01, 1]: midpoints, not certified
xd = range(0.01, 1; length = 400)
for (g, js) in enumerate((1:5, 6:10, 11:15, 16:20))
    p = plot(; xlabel = "x", ylabel = "normalised", legend = :outertopright, size = (800, 450))
    for j in js
        c = Float64.(d.U[:, j])
        u = [evalpoly(x - 1, c) for x in xd]
        plot!(p, xd, u ./ maximum(abs, u); label = "u_$j / max|u_$j|")
    end
    savefig(p, joinpath(IMG, "duals_$(first(js))_$(last(js)).pdf"))
end

# ---------------------------------------------------------------------------- worked examples
open(joinpath(DATA, "sup_usage.tex"), "w") do io
    stamp(io)
    ex = [("distribution_function(d, 1, 0.5)", () -> distribution_function(d, 1, 0.5)),
          ("deviation(d, 3, 0.5)", () -> deviation(d, 3, 0.5)),
          ("digit_probability(d, 2, 1)", () -> digit_probability(d, 2, 1)),
          ("eigenfunction(d, 2, 0.5)", () -> eigenfunction(d, 2, 0.5)),
          ("expansion_error(d, 5, 2)", () -> expansion_error(d, 5, 2))]
    println(io, "\\begin{verbatim}")
    for (code, f) in ex
        v = f()
        txt = v isa GKWData.Enclosure ?
              string(@sprintf("%.30e", v.mid), " ± ", fmtrad(v.rad)) :
              "(tail = $(fmtrad(v.tail)), modes = $(fmtrad(v.modes)))"
        println(io, "julia> ", code); println(io, txt); println(io)
    end
    println(io, "\\end{verbatim}")
    println(io, "% the midpoints above are printed to 31 digits, the radii rounded up to two")
end
@printf("wall clock %.1f s, files in %s\n", time() - T0, OUT)
