# Sections 5.3-5.5 of the Gauss paper (numerical_results_subsections.tex) and their figures,
# from the deposit of a gkw_spectrum run, by filling examples/templates/numerical_results_subsections.tex.
#
#   julia +1.12 --project=. -t 16 examples/gkw_numerics_section.jl [deposit_dir] [run_dir]
#
# deposit_dir: the files of schema gkw-certified/2 and the summary record (default
#   ~/ResearchData/GKW_Data/dataverse_HKM3Y2.v3);
# run_dir: the run directory of examples/gkw_spectrum.jl, read only when the summary record
#   predates the rows ks, dimQ and alpha_frame (the depth k_s, dim Q and the frame defect
#   α ≥ ‖I − Q*Q‖ of the split certificate) (default ~/ResearchData/GKW_Data/gkw_spectrum.K2048.N100.<host>).
# Output: ~/ResearchData/GKW_Data/gkw_numerics_section.<host>/, data/numerical_results_subsections.tex
# and images/{integrated_spectral_progressive,spectral_convergence,eigenfunctions_1_6}.pdf, copied
# into the paper by GKW1/numerics/refresh.sh.
#
# Every bound is printed rounded up from the value on record (lower bounds do not occur); values
# written with ≈ are midpoints and claim nothing.

ENV["GKSwstype"] = "100"
using GKWExperiments, Printf, Dates, Serialization
using GKWExperiments.GKWData
using CertifiedPseudospectra, BallArithmetic
using Plots
gr()

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const DEP = get(ARGS, 1, joinpath(homedir(), "ResearchData", "GKW_Data", "dataverse_HKM3Y2.v3"))
const RUNDIR = get(ARGS, 2, joinpath(homedir(), "ResearchData", "GKW_Data", "gkw_spectrum.K2048.N100.$HOST"))
const OUT = joinpath(homedir(), "ResearchData", "GKW_Data", "$SCRIPT.$HOST")
const TEMPLATE = joinpath(@__DIR__, "templates", "numerical_results_subsections.tex")
mkpath(joinpath(OUT, "data")); mkpath(joinpath(OUT, "images"))
const COMMIT = readchomp(`git -C $(pkgdir(GKWExperiments)) rev-parse --short HEAD`)
const DIRTY = !isempty(readchomp(`git -C $(pkgdir(GKWExperiments)) status --porcelain`))
const T0 = time()
setprecision(BigFloat, 2048)

# ---------------------------------------------------------------------------- reading
rows(path) = [split(l, '\t') for l in eachline(path) if !startswith(l, '#') && !isempty(strip(l))]
header(path) = [l for l in eachline(path) if startswith(l, '#')]
rec = Dict(String(r[1]) => (String(r[2]), String(r[3])) for r in rows(joinpath(DEP, "gkw_spectrum_summary.tsv"))[2:end])
recv(k) = parse(BigFloat, rec[k][2])
sd = rows(joinpath(DEP, "gkw_spectral_data.tsv"))
cols = Dict(String(c) => i for (i, c) in enumerate(sd[1]))
col(name) = [parse(BigFloat, r[cols[name]]) for r in sd[2:end]]
tailf = Dict(String(r[1]) => String(r[2]) for r in rows(joinpath(DEP, "gkw_tail.tsv"))[2:end])
hdr = header(joinpath(DEP, "gkw_spectral_data.tsv"))
getint(key) = parse(Int, split(first(filter(l -> occursin("$key = ", l), hdr)), "= ")[2])

K = parse(Int, tailf["K"]); bits = parse(Int, tailf["precision_bits"]); N = parse(Int, tailf["N"])
d = load_spectral_data(DEP; precision = 2048)

# the depth k_s, dim Q and the frame defect α: from the summary record; records written before
# they were added there (commit of 2026-12-11) are read from the run directory instead
if haskey(rec, "ks")
    ks = parse(Int, rec["ks"][2]); dimQ = parse(Int, rec["dimQ"][2])
    alpha_frame = recv("alpha_frame")
else
    logtxt = read(first(filter(f -> startswith(basename(f), "gkw_spectrum.") && endswith(f, ".log"),
        readdir(RUNDIR; join = true))), String)
    ks = parse(Int, match(r"depth search: ks = (\d+)", logtxt).captures[1])
    cert = deserialize(joinpath(RUNDIR, "bulk", "cert_ks$ks.jls"))
    alpha_frame = big(cert.sc.α)            # Float64 upper bound held by the certificate
    dimQ = cert.sc.k
end

# ---------------------------------------------------------------------------- formatting
# x ≥ 0 printed with `sig` significant digits, rounded up: "m\times10^{e}"
function up(x::Real, sig::Int; tex = true)
    x = big(x)
    x == 0 && return "0"
    e = floor(Int, log10(x))
    m = setrounding(() -> ceil(x / BigFloat(10)^(e - sig + 1)), BigFloat, RoundUp)
    if m >= BigFloat(10)^sig
        m /= 10; e += 1; m = ceil(m)
    end
    digits = string(BigInt(m))
    mant = length(digits) > 1 ? digits[1] * "." * digits[2:end] : digits
    tex ? (e == 0 ? mant : "$mant\\times10^{$e}") : "$(mant)e$e"
end
function approx(x::Real, sig::Int)
    s = @sprintf("%.*e", sig - 1, Float64(x))
    m, e = split(s, 'e')
    ei = parse(Int, e)
    ei == 0 ? m : "$m\\times10^{$ei}"
end
function fixed_up(x::Real, sig::Int)                    # 0.06026382-style, rounded up
    s = up(x, sig; tex = false); m, e = split(s, 'e'); e = parse(Int, e)
    dgt = replace(m, "." => "")
    e < 0 ? "0." * "0"^(-e - 1) * dgt : s
end

lam = col("lambda_mid"); rlam = col("lambda_rad"); prad = col("proj_rad_L")
alpha = col("alpha"); crad = col("circle_radius")
jmax = argmax(rlam)
rho = recv("R_exterior")
# ‖R_N(n)‖ ≤ C ρ^{n+1} in H²(D_1), C of prop:tail-one-space (GKWData.tail_constant; tail_bound
# is √π times this, the bound on the integral in the supremum norm)
C = setprecision(BigFloat, d.precision) do
    GKWData.tail_constant(d, GKWData.density_data(d, nothing))
end
Fn(n, j) = up(recv("Fn_sup_err_n$(n)_j0$(j)"), 7)
Fn_table = join(["\$$n\$ & \$$(Fn(n, 1))\$ & \$$(Fn(n, 2))\$\\\\" for n in (1, 2, 5, 10)], "\n")

vals = Dict(
    "K" => string(K), "Kp1" => string(K + 1), "bits" => string(bits), "N" => string(N),
    "Np1" => string(N + 1), "ks" => string(ks), "dimQ" => string(dimQ),
    "frame_sentence" => ks == 0 ? "the frame is spanned by the \$$N\$ approximate eigenvectors alone" :
        "the frame is spanned by the approximate eigenvectors and \$$ks\$ singular vectors on each side",
    "eps_K" => up(recv("eps_K_red_big"), 7), "beta_K" => fixed_up(recv("beta_K_red"), 7),
    "rho" => approx(rho, 17), "alpha_frame" => up(alpha_frame, 4),
    "gbar" => up(recv("gbar"), 4), "gamma1" => up(recv("gamma1"), 4), "gamma2" => up(recv("gamma2"), 4),
    "M_A" => up(recv("M_A"), 7), "alpha_max" => up(maximum(alpha), 3),
    "rmin_exp" => "10^{$(floor(Int, log10(minimum(crad))))}",
    "rlam_max" => up(rlam[jmax], 7), "rlam_argmax" => string(jmax),
    "rlam_last" => up(rlam[N], 7), "lam_last" => approx(lam[N], 5),
    "e_first" => up(prad[1], 2), "e_last" => up(prad[N], 2),
    "Q1_norm" => up(recv("Q1_norm"), 7),
    "tail_prefactor" => up(C, 3), "rho_short" => up(rho, 3),
    "tail_n10" => up(tail_bound(d, 10), 2), "Fn_table" => Fn_table,
    "provenance" => join(["% GKWExperiments $COMMIT$(DIRTY ? " (dirty)" : ""), on $HOST, $(now())",
        "% from the deposit $DEP: " * strip(first(filter(l -> occursin("GKWExperiments", l), hdr)), ['#', ' ']),
        haskey(rec, "ks") ? "% k_s, dim Q and alpha from its summary record" : "% and k_s, dim Q, alpha from the run directory $RUNDIR"], "\n"))
txt = read(TEMPLATE, String)
for (k, v) in vals
    global txt = replace(txt, "{{$k}}" => v)
end
occursin(r"\{\{[A-Za-z_0-9]+\}\}", txt) && error("a placeholder is left: $(match(r"\{\{[A-Za-z_0-9]+\}\}", txt).match)")
write(joinpath(OUT, "data", "numerical_results_subsections.tex"), txt)

# ---------------------------------------------------------------------------- figures
# F_n^{(j0)} at x = i/128 from the deposit (gkw_Fn_values.tsv, enclosures written by the run)
fv = rows(joinpath(DEP, "gkw_Fn_values.tsv"))[2:end]
Fval(n, j0) = begin
    sel = [r for r in fv if r[1] == string(n) && r[2] == string(j0)]
    sort!(sel; by = r -> parse(Float64, r[3]))
    ([parse(Float64, r[3]) for r in sel], [Float64(parse(BigFloat, r[4])) for r in sel])
end
panels = map(2:6) do j0
    p = plot(; title = "j0 = $j0", legend = j0 == 2 ? :topright : false, xlabel = "x")
    for (n, c) in ((1, :blue), (2, :red), (5, :green))
        x, y = Fval(n, j0)
        plot!(p, x, y; color = c, label = "n = $n")
    end
    vline!(p, [1 / k for k in 2:10]; color = :gray, linestyle = :dot, label = false)
    p
end
savefig(plot(panels...; layout = (3, 2), size = (900, 900)), joinpath(OUT, "images", "integrated_spectral_progressive.pdf"))

xs = range(0, 1; length = 129)
vtab = Dict(j => [Float64(eigenfunction(d, j, x).mid) for x in xs] for j in 1:N)
S(n) = sum(Float64(d.lambda[j])^n * Float64(d.ell[j]) .* vtab[j] for j in 1:N)
p = plot(; xlabel = "x", ylabel = "S_N(n, x)", legend = :topright)
for n in (0, 1, 2, 5)
    plot!(p, xs, S(n); label = "n = $n")
end
plot!(p, xs, 1 ./ (log(2) .* (1 .+ xs)); color = :black, linestyle = :dash, label = "1/((1+x) ln 2)")
savefig(p, joinpath(OUT, "images", "spectral_convergence.pdf"))

ef = map(1:6) do j
    plot(xs, vtab[j]; title = @sprintf("λ = %.4g, ℓ(1) = %.4g", Float64(d.lambda[j]), Float64(d.ell[j])),
        legend = false, xlabel = "x")
end
savefig(plot(ef...; layout = (2, 3), size = (1000, 600)), joinpath(OUT, "images", "eigenfunctions_1_6.pdf"))

@printf("wall clock %.1f s, files in %s\n", time() - T0, OUT)
