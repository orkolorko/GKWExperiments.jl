# The tables and figures of the paper and its supplement, from the deposit of a run of
# examples/gkw_spectrum.jl, read back through GKWData.
#
#   julia +1.12 --project=. -t 64 examples/gkw_paper_data.jl [run directory]
#
# The run directory defaults to ~/ResearchData/GKW_Data/gkw_spectrum.K2048.N100.<host>. The files of
# its data/ are read with load_spectral_data at their precision_bits: the files of the latest
# `continue` run where they exist, those of the run from scratch otherwise. Nothing is computed
# that the deposit does not carry, apart from evaluations of the expansion and their radii.
#
# Output, in the run directory:
#   data/<table>.gkw_paper_data.<host>.tex   LaTeX tables, \input by the supplement:
#       run_parameters        the constants of the run (S-tab:run-parameters)
#       spectral_data         lambda_j, r_j, alpha_j, M_j for every j (S-tab:spectral-data)
#       spectral_coefficients ell_j(1), its radius and certified sign (S-tab:spectral-coefficients)
#       tail_bounds           the sup-norm error of the expansion of G_n (S-tab:tail-bounds-sample)
#   images/<figure>.gkw_paper_data.<host>.pdf
#       eigenfunctions_1_6, eigenfunctions_<a>_<b> (ten to a figure), integrated_spectral_progressive,
#       spectral_convergence
#   data/figure_radii.gkw_paper_data.<host>.tsv   the largest radius over the points of each curve
#
# Every number printed in a table is an enclosure: a decimal and a radius that covers both the
# certified radius and the rounding of the decimal, written rounded up (fmt_upper).

ENV["GKSwstype"] = "100"
using GKWExperiments, CertifiedRecords, CairoMakie, Printf, Dates

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const RUN = length(ARGS) >= 1 ? abspath(ARGS[1]) :
    joinpath(homedir(), "ResearchData", "GKW_Data", "gkw_spectrum.K2048.N100.$HOST")
const DD = joinpath(RUN, "data")
const IMG = joinpath(RUN, "images")
mkpath(IMG)
const COMMIT = readchomp(`git -C $(pkgdir(GKWExperiments)) rev-parse HEAD`)
const T0 = time()
say(args...) = (println(args...); flush(stdout))

header = run_header(GKWExperiments, "examples/$SCRIPT.jl"; RUN)
say(header)

# the deposit: the continue run's file where there is one, else the run from scratch's
depfile(base) = (f = "$base.gkw_spectrum.continue.$HOST.tsv"; isfile(joinpath(DD, f)) ? f :
                 "$base.gkw_spectrum.$HOST.tsv")
const FILES = Dict("$b.tsv" => depfile(b) for b in ("gkw_spectral_data", "gkw_eigenvectors",
    "gkw_duals", "gkw_tail"))
foreach(((k, v),) -> say("# $k <- $v"), FILES)
const BITS = parse(Int, match(r"precision_bits = (\d+)",
    read(joinpath(DD, FILES["gkw_spectral_data.tsv"]), String)).captures[1])
d = load_spectral_data(DD; precision = BITS, files = FILES)
say(d)
const N = length(d.lambda)
const SD = GKWExperiments.GKWData.table(joinpath(DD, FILES["gkw_spectral_data.tsv"]))
# the floats of the summary record (read_summary stops on the row K_red, an integer of kind
# `exact` written with no bits, so the rows are read with read_record and read_endpoint)
const SUMMARY = Dict(r["quantity"] => read_endpoint(r["value"], r["bits"])
    for r in last(read_record(joinpath(DD, replace(FILES["gkw_tail.tsv"],
        "gkw_tail.gkw_spectrum" => "gkw_spectrum.summary")))) if !isempty(r["bits"]))
const LOG = read(joinpath(RUN, "gkw_spectrum.$HOST.log"), String)
const SCRATCH_HEADER = readlines(joinpath(DD, "gkw_spectrum.summary.$HOST.tsv"))[1:4]
const FNERR = let rows = [split(l, '\t') for l in eachline(joinpath(DD, depfile("gkw_Fn_error")))
                          if !startswith(l, '#')][2:end]
    Dict((parse(Int, r[1]), parse(Int, r[2])) => (parse(BigFloat, r[3]), parse(BigFloat, r[4]))
         for r in rows)
end

# ---------------------------------------------------------------------------- printing
# an enclosure mid ± rad printed with `digits` significant digits: the radius written covers rad
# and the rounding of the decimal (the decimal is converted at 4096 bits, and 2^-4000 |mid| more
# covers that conversion)
function enc(mid::BigFloat, rad::BigFloat; digits = 20)
    s = @sprintf("%.*e", digits - 1, mid)
    r = setprecision(BigFloat, 4096) do
        setrounding(BigFloat, RoundUp) do
            BigFloat(rad) + abs(BigFloat(s) - mid) + abs(mid) * BigFloat(2)^-4000
        end
    end
    return s, fmt_upper(Upper(r); digits = 2)
end
# LaTeX of a decimal d.ddd…e±XX
function tex(s::AbstractString)
    m = match(r"^([+-]?[0-9.]+)e([+-]\d+)$", s)
    m === nothing && return "\$$s\$"
    e = parse(Int, m.captures[2])
    return e == 0 ? "\$$(m.captures[1])\$" : "\$$(m.captures[1]) \\times 10^{$e}\$"
end
up(x) = fmt_upper(Upper(BigFloat(x)); digits = 3)
stamp(io) = (println(io, "% ", SCRIPT, ".jl, GKWExperiments ", COMMIT, ", ", now(), ", ", HOST);
             foreach(((k, v),) -> println(io, "% ", k, " <- ", v), FILES))

# ---------------------------------------------------------------------------- tables
logval(re) = (m = match(re, LOG); m === nothing ? "?" : m.captures[1])
open(joinpath(DD, "run_parameters.$SCRIPT.$HOST.tex"), "w") do io
    stamp(io)
    rows = [
        ("Truncation \$K\$", string(size(d.V, 1) - 1)),
        ("Working precision (bits)", string(BITS)),
        ("Eigenvalues certified \$N\$", string(N)),
        ("Circle radius \$\\rho\$", tex(@sprintf("%.16e", d.rho))),
        ("\$\\varepsilon_K \\ge \\|L - \\Pi_K L\\|\$", tex(up(d.eps_K))),
        ("\$\\beta_K \\ge \\|\\Pi_K L (I - \\Pi_K)\\|\$", tex(up(d.beta_K))),
        ("\$M_A \\ge \\sup_{|z|=\\rho}\\|(z - A_K)^{-1}\\|\$", tex(up(d.M_A))),
        ("\$\\|Q_N\\mathbf 1\\| \\le\$", tex(up(d.Q1_norm))),
        ("Frame depth \$k_s\$", logval(r"depth search: ks = (\d+)")),
        ("\$\\dim Q\$", logval(r"dim Q = (\d+)")),
        ("\$\\bar g \\ge \\|G_{22}\\|\$", tex(up(SUMMARY["gbar"]))),
        ("\$\\gamma_1\$", tex(up(SUMMARY["gamma1"]))),
        ("\$\\gamma_2\$", tex(up(SUMMARY["gamma2"]))),
        ("Machine", replace(SCRATCH_HEADER[1], r"^# examples/gkw_spectrum.jl on (\S+),.*" => s"\1")),
        ("Threads", replace(SCRATCH_HEADER[2], r"^# GKWExperiments \S+, julia \S+, " => "")),
        ("Wall clock of the run (s)", replace(SCRATCH_HEADER[4], r"^# wall clock ([0-9.]+) s" => s"\1")),
    ]
    println(io, "\\begin{table}[ht]\n\\centering")
    println(io, "\\caption{Constants of the certification at \$K = $(size(d.V, 1) - 1)\$, \$N = $N\$.}")
    println(io, "\\label{S-tab:run-parameters}")
    println(io, "\\begin{tabular}{ll}\n\\toprule\nQuantity & Value \\\\\n\\midrule")
    foreach(((a, b),) -> println(io, a, " & ", b, " \\\\"), rows)
    println(io, "\\bottomrule\n\\end{tabular}\n\\end{table}")
end

col(name) = parse.(BigFloat, SD[name])
open(joinpath(DD, "spectral_data.$SCRIPT.$HOST.tex"), "w") do io
    stamp(io)
    α, M = col("alpha"), col("resolvent_sup_L")
    println(io, "\\begin{longtable}{rlllll}")
    println(io, "\\caption{The eigenvalues \$\\lambda_j\$ of \$L\$ on \$H^2(D_1)\$: ",
        "\$|\\lambda_j - \\hat\\lambda_j| \\le\$ the radius (which includes the rounding of the 20 digits shown), ",
        "the radius \$r_j\$ of the isolating circle, the small-gain factor \$\\alpha_j\$ and ",
        "\$M_j \\ge \\sup_{\\Gamma_j}\\|(z - L)^{-1}\\|\$.}")
    println(io, "\\label{S-tab:spectral-data}\\\\")
    h = "\\toprule\n\$j\$ & \$\\hat\\lambda_j\$ & radius & \$r_j\$ & \$\\alpha_j\$ & \$M_j\$ \\\\\n\\midrule"
    println(io, h, "\n\\endfirsthead\n\\multicolumn{6}{c}{\\textit{continued}} \\\\\n", h, "\n\\endhead")
    for j in 1:N
        s, r = enc(d.lambda[j], d.lambda_radius[j])
        println(io, j, " & ", tex(s), " & ", tex(r), " & ", tex(@sprintf("%.3e", d.circle_radius[j])),
            " & ", tex(up(α[j])), " & ", tex(up(M[j])), " \\\\")
    end
    println(io, "\\bottomrule\n\\end{longtable}")
end

# |ℓ_j(1) − ℓ̂_j(1)| = |<P_j 1 − ℓ̂ v̂, v̂>| ≤ ‖P_j 1 − ℓ̂ v̂‖ ‖v̂‖ (v_j normalised by <v_j, v̂_j> = 1)
open(joinpath(DD, "spectral_coefficients.$SCRIPT.$HOST.tex"), "w") do io
    stamp(io)
    sgn = SD["ell1_sign_certified"]
    println(io, "\\begin{longtable}{rlll}")
    println(io, "\\caption{The spectral coefficients \$\\ell_j(\\mathbf 1)\$, with \$v_j\$ normalised by ",
        "\$\\langle v_j, \\hat v_j\\rangle = 1\$ and \$\\|\\hat v_j\\| = 1\$, \$\\hat v_j(1) > 0\$: ",
        "\$|\\ell_j(\\mathbf 1) - \\hat\\ell_j(\\mathbf 1)| \\le \\|P_j\\mathbf 1 - \\hat\\ell_j(\\mathbf 1)\\hat v_j\\|\\,\\|\\hat v_j\\|\$, ",
        "plus the rounding of the 20 digits shown; and whether the sign of \$\\ell_j(\\mathbf 1)\$ is certified.}")
    println(io, "\\label{S-tab:spectral-coefficients}\\\\")
    h = "\\toprule\n\$j\$ & \$\\hat\\ell_j(\\mathbf 1)\$ & radius & sign \\\\\n\\midrule"
    println(io, h, "\n\\endfirsthead\n\\multicolumn{4}{c}{\\textit{continued}} \\\\\n", h, "\n\\endhead")
    for j in 1:N
        nv = setrounding(() -> sqrt(sum(abs2, view(d.V, :, j))), BigFloat, RoundUp) *
             (1 + BigFloat(2)^(20 - BITS))
        rad = setrounding(() -> d.P1_radius[j] * nv, BigFloat, RoundUp)
        s, r = enc(d.ell[j], rad)
        println(io, j, " & ", tex(s), " & ", tex(r), " & ", sgn[j] == "YES" ? "certified" : "--", " \\\\")
    end
    println(io, "\\bottomrule\n\\end{longtable}")
end

open(joinpath(DD, "tail_bounds.$SCRIPT.$HOST.tex"), "w") do io
    stamp(io)
    ns = sort(unique(first.(collect(keys(FNERR)))))
    println(io, "\\begin{table}[ht]\n\\centering")
    println(io, "\\caption{Upper bounds on \$\\sup_{x\\in[0,1]}\$ of the error of the expansion with \$N = $N\$ ",
        "of \$F_n(x) = \\int_0^x L^n\\mathbf 1\$ (\$j_0 = 1\$) and of \$F_n(x) - \\log_2(1+x)\$ (\$j_0 = 2\$): ",
        "the remainder \$\\sqrt\\pi\\,\\|L^nQ_N\\mathbf 1\\|\$-bound, and the errors of the computed modes \$j \\ge j_0\$.}")
    println(io, "\\label{S-tab:tail-bounds-sample}")
    println(io, "\\begin{tabular}{rlll}\n\\toprule")
    println(io, "\$n\$ & remainder & modes, \$j_0 = 2\$ & total, \$j_0 = 1\$ \\\\\n\\midrule")
    for n in ns
        t1, m1 = FNERR[(n, 1)]; t2, m2 = FNERR[(n, 2)]
        tot = setrounding(() -> t1 + m1, BigFloat, RoundUp)
        println(io, n, " & ", tex(up(t1)), " & ", tex(up(m2)), " & ", tex(up(tot)), " \\\\")
    end
    println(io, "\\bottomrule\n\\end{tabular}\n\\end{table}")
end
say("# tables written")

# ---------------------------------------------------------------------------- figures
RADII = Tuple{String,String,Float64}[]     # (figure, curve, max radius over its points)
note!(fig, curve, encs) = push!(RADII, (fig, curve, Float64(maximum(e.rad for e in encs), RoundUp)))
Fl(e) = Float64(e.mid)

const XE = [i // 500 for i in 5:495]                 # 0.01 .. 0.99
EF = Matrix{Any}(undef, length(XE), N)
Threads.@threads for j in 1:N
    for (i, x) in enumerate(XE)
        EF[i, j] = eigenfunction(d, j, x)
    end
end
say(@sprintf("# eigenfunctions evaluated: %.1f s", time() - T0))
xs = Float64.(XE)
function title_of(j)
    λ, ℓ = Float64(d.lambda[j]), Float64(d.ell[j])
    abs(λ) >= 0.01 ? @sprintf("v_%d  (λ=%.4f, ℓ=%+.3f)", j, λ, ℓ) :
    abs(λ) >= 1e-6 ? @sprintf("v_%d  (λ=%.2e, ℓ=%+.2e)", j, λ, ℓ) :
                     @sprintf("v_%d  (λ=%.1e, ℓ=%+.1e)", j, λ, ℓ)
end
function grid_figure(js, ncol, name)
    nrow = cld(length(js), ncol)
    fig = Figure(size = (240 * ncol, 250 * nrow), fontsize = 10)
    for (i, j) in enumerate(js)
        row, c = divrem(i - 1, ncol) .+ (1, 1)
        ax = Axis(fig[row, c]; xlabel = "x", ylabel = "v_$j(x)", title = title_of(j), titlesize = 9)
        lines!(ax, xs, Fl.(EF[:, j]); color = :steelblue, linewidth = 1.2)
        hlines!(ax, [0.0]; color = :gray70, linestyle = :dash, linewidth = 0.5)
        note!(name, "v_$j", EF[:, j])
    end
    save(joinpath(IMG, "$name.$SCRIPT.$HOST.pdf"), fig)
end
grid_figure(1:6, 3, "eigenfunctions_1_6")
for a in 1:10:N
    grid_figure(a:min(a + 9, N), 5, "eigenfunctions_$(a)_$(min(a + 9, N))")
end

# integrated expansion with the first j0 − 1 modes removed, n = 1, 2, 5
const XI = [i // 400 for i in 2:398]
cases = [(j0, n) for j0 in 2:6 for n in (1, 2, 5)]
IS = Dict{Tuple{Int,Int},Vector{Any}}()
for c in cases
    IS[c] = Vector{Any}(undef, length(XI))
end
Threads.@threads for k in 1:length(cases) * length(XI)
    c = cases[cld(k, length(XI))]; i = mod1(k, length(XI))
    IS[c][i] = partial_distribution(d, c[2], XI[i], c[1])
end
say(@sprintf("# integrated expansion evaluated: %.1f s", time() - T0))
let fig = Figure(size = (900, 1100), fontsize = 12), xi = Float64.(XI)
    colors = [:steelblue, :firebrick, :seagreen]
    for (row, j0) in enumerate(2:6)
        ax = Axis(fig[row, 1]; ylabel = L"F_n^{(%$j0)}(x)",
            title = @sprintf("Removed: v₁–v_%d  (dominant: λ_%d = %.4g)", j0 - 1, j0, Float64(d.lambda[j0])),
            titlesize = 11)
        row == 5 && (ax.xlabel = L"x")
        for (i, n) in enumerate((1, 2, 5))
            e = IS[(j0, n)]
            note!("integrated_spectral_progressive", "j0=$j0 n=$n", e)
            amp = maximum(abs, Fl.(e)); rmax = maximum(Float64(q.rad, RoundUp) for q in e)
            lines!(ax, xi, Fl.(e); color = colors[i], linewidth = 1.5,
                label = @sprintf("n = %d  (amp %.1e, radius ≤ %.1e)", n, amp, rmax))
        end
        hlines!(ax, [0.0]; color = :gray70, linestyle = :dash, linewidth = 0.5)
        for k in 2:8
            vlines!(ax, [1 / k]; color = (:gray40, 0.3), linestyle = :dot, linewidth = 0.5)
        end
        axislegend(ax; position = :rt, framevisible = true, labelsize = 9)
    end
    save(joinpath(IMG, "integrated_spectral_progressive.$SCRIPT.$HOST.pdf"), fig)
end

# S_N(n, x)/λ_1^n = Σ_j (λ_j/λ_1)^n ℓ_j(1) v_j(x), midpoints, against ℓ_1(1) v_1(x)
let fig = Figure(size = (700, 450), fontsize = 12)
    ax = Axis(fig[1, 1]; xlabel = "x", ylabel = "S_$N(n, x) / λ₁ⁿ",
        title = "Convergence of S_$N(n, x)/λ₁ⁿ to ℓ₁(1) v₁(x)")
    colors = [:gray60, :cornflowerblue, :salmon, :goldenrod, :mediumpurple, :seagreen]
    V = [EF[i, j].mid for i in eachindex(XE), j in 1:N]
    for (i, n) in enumerate((0, 1, 2, 5, 10, 20))
        w = [(d.lambda[j] / d.lambda[1])^n * d.ell[j] for j in 1:N]
        lines!(ax, xs, Float64.(V * w); color = colors[i], linewidth = 1.2, label = "n = $n")
    end
    lines!(ax, xs, Float64.(d.ell[1] .* V[:, 1]); color = :black, linewidth = 2.5, linestyle = :dash,
        label = "ℓ₁(1) v₁(x)")
    axislegend(ax; position = :rt)
    save(joinpath(IMG, "spectral_convergence.$SCRIPT.$HOST.pdf"), fig)
end

open(joinpath(DD, "figure_radii.$SCRIPT.$HOST.tsv"), "w") do io
    println(io, "# ", SCRIPT, ".jl, GKWExperiments ", COMMIT, ", ", now(), ", ", HOST)
    println(io, "# the largest radius (GKWData) over the points plotted of each curve; the curves are drawn at the midpoints")
    println(io, "figure\tcurve\tmax_radius")
    foreach(r -> println(io, r[1], '\t', r[2], '\t', fmt_upper(Upper(r[3]); digits = 3)), RADII)
end
say(@sprintf("# wall clock %.1f s", time() - T0))
