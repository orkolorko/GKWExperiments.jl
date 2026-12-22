# Sections 5.3-5.5 of the Gauss paper (numerical_results_subsections.tex) and their figures,
# from the deposit of a gkw_spectrum run, by filling examples/templates/numerical_results_subsections.tex.
#
#   julia +1.12 --project=. -t 16 examples/gkw_numerics_section.jl [deposit_dir] [run_dir] [out_dir]
#
# run_dir: the run directory of examples/gkw_spectrum.jl (default
#   ~/ResearchData/GKW_Data/gkw_spectrum.K2048.N100.rump2022.<host>, the run whose compression is
#   counted by verifyeigall, Rump 2022, Theorem 2.2); its saved certificate bulk/cert_ks<k_s>.jls
#   gives the count of Section 5.3 (the discs, their largest radius, etaG = eta_alpha + varrho and
#   the least sigma_11 on |z| = rho), and the log k_s when the summary record predates the rows ks,
#   dimQ and alpha_frame;
# deposit_dir: the files of schema gkw-certified/2 and the summary record, under the names of the
#   deposit (gkw_spectral_data.tsv, ...) or of the run (gkw_spectral_data.gkw_spectrum[.continue].<host>.tsv,
#   gkw_spectrum.summary[.continue].<host>.tsv) (default run_dir/data);
# out_dir: default ~/ResearchData/GKW_Data/gkw_numerics_section.<host>.
# Output: out_dir/data/numerical_results_subsections.tex and
# images/{integrated_spectral_progressive,spectral_convergence,eigenfunctions_1_6}.pdf, copied
# into the paper by GKW1/numerics/refresh.sh.
#
# Every bound is printed rounded up from the value on record, and the one lower bound (sigma_11)
# rounded down; values written with ≈ are midpoints and claim nothing.

ENV["GKSwstype"] = "100"
using GKWExperiments, Printf, Dates, Serialization
using GKWExperiments.GKWData
using CertifiedPseudospectra, BallArithmetic
using Plots
gr()

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const RUNDIR = get(ARGS, 2, joinpath(homedir(), "ResearchData", "GKW_Data", "gkw_spectrum.K2048.N100.rump2022.$HOST"))
const DEP = get(ARGS, 1, joinpath(RUNDIR, "data"))
const OUT = get(ARGS, 3, joinpath(homedir(), "ResearchData", "GKW_Data", "$SCRIPT.$HOST"))
const TEMPLATE = joinpath(@__DIR__, "templates", "numerical_results_subsections.tex")
mkpath(joinpath(OUT, "data")); mkpath(joinpath(OUT, "images"))
const COMMIT = readchomp(`git -C $(pkgdir(GKWExperiments)) rev-parse --short HEAD`)
const DIRTY = !isempty(readchomp(`git -C $(pkgdir(GKWExperiments)) status --porcelain`))
const T0 = time()
setprecision(BigFloat, 2048)

# ---------------------------------------------------------------------------- reading
rows(path) = [split(l, '\t') for l in eachline(path) if !startswith(l, '#') && !isempty(strip(l))]
header(path) = [l for l in eachline(path) if startswith(l, '#')]
# a file of the deposit by its name there (gkw_tail.tsv), or by the name the run gave it
# (gkw_tail.gkw_spectrum[.continue].<host>.tsv); the summary record is gkw_spectrum_summary.tsv in
# the deposit and gkw_spectrum.summary[.continue].<host>.tsv in the run
function depfile(base)
    isfile(joinpath(DEP, "$base.tsv")) && return "$base.tsv"
    pat = base == "gkw_spectrum_summary" ? r"^gkw_spectrum\.summary(\.continue)?\.[^.]+\.tsv$" :
          Regex("^" * base * raw"\.gkw_spectrum(\.continue)?\.[^.]+\.tsv$")
    fs = filter(f -> occursin(pat, f), readdir(DEP))
    length(fs) == 1 || error("$DEP: expected one file for $base, found $(fs)")
    return only(fs)
end
const DEPFILES = Dict("$b.tsv" => depfile(b) for b in ("gkw_spectral_data", "gkw_eigenvectors",
    "gkw_duals", "gkw_tail", "gkw_spectrum_summary", "gkw_Fn_values"))
dep(name) = joinpath(DEP, DEPFILES[name])
rec = Dict(String(r[1]) => (String(r[2]), String(r[3])) for r in rows(dep("gkw_spectrum_summary.tsv"))[2:end])
recv(k) = parse(BigFloat, rec[k][2])
sd = rows(dep("gkw_spectral_data.tsv"))
cols = Dict(String(c) => i for (i, c) in enumerate(sd[1]))
col(name) = [parse(BigFloat, r[cols[name]]) for r in sd[2:end]]
tailf = Dict(String(r[1]) => String(r[2]) for r in rows(dep("gkw_tail.tsv"))[2:end])
hdr = header(dep("gkw_spectral_data.tsv"))
getint(key) = parse(Int, split(first(filter(l -> occursin("$key = ", l), hdr)), "= ")[2])

K = parse(Int, tailf["K"]); bits = parse(Int, tailf["precision_bits"]); N = parse(Int, tailf["N"])
d = load_spectral_data(DEP; precision = 2048, files = DEPFILES)

# the depth k_s, dim Q and the frame defect α: from the summary record; records written before
# they were added there (commit of 2026-12-11) are read from the run directory instead
if haskey(rec, "ks")
    ks = parse(Int, rec["ks"][2]); dimQ = parse(Int, rec["dimQ"][2])
    alpha_frame = recv("alpha_frame")
else
    logtxt = read(first(filter(f -> startswith(basename(f), "gkw_spectrum.") && endswith(f, ".log"),
        readdir(RUNDIR; join = true))), String)
    ks = parse(Int, match(r"depth search: ks = (\d+)", logtxt).captures[1])
end
# the saved certificate of the run (CertifiedPseudospectra.certify_split and count_exterior): the
# count of the compression must be that of verifyeigall (Rump 2022, Theorem 2.2), which the text
# states, with every cluster a certified singleton and the spectrum covered
cert = deserialize(joinpath(RUNDIR, "bulk", "cert_ks$ks.jls"))
haskey(rec, "ks") || (alpha_frame = big(cert.sc.α); dimQ = cert.sc.k)
cert.sc.α == Float64(alpha_frame) && cert.sc.k == dimQ ||
    error("the certificate in $RUNDIR is not that of the deposit $DEP (alpha, dim Q)")
comp = cert.sc.comp
comp isa BallArithmetic.VerifyEigAllResult ||
    error("the count of the compression is $(typeof(comp)), not verifyeigall (Rump 2022)")
(comp.spectrum_covered && all(comp.certified) && all(c -> length(c) == 1, comp.clusters)) ||
    error("verifyeigall: not every cluster is a certified singleton with the spectrum covered")
dctr, drad, _, _ = BallArithmetic.inclusion_discs(comp)
(cert.ok && cert.count == N && BallArithmetic.eigencount_outside(comp, cert.chk.radius) == (N, true) &&
    length(dctr) == N) || error("the count outside |z| = rho is not $N")
cert.chk.minσ11 > cert.sc.etaG || error("sigma_11 <= etaG on |z| = rho")
(iszero(cert.chk.center) && cert.chk.radius == Float64(recv("R_exterior"))) || error("the certificate's circle is not R_exterior")

# ---------------------------------------------------------------------------- formatting
# x > 0 printed with `sig` significant digits, rounded down (a lower bound)
function down(x::Real, sig::Int)
    x = big(x)
    e = floor(Int, log10(x))
    m = setrounding(() -> floor(x / BigFloat(10)^(e - sig + 1)), BigFloat, RoundDown)
    digits = string(BigInt(m))
    mant = length(digits) > 1 ? digits[1] * "." * digits[2:end] : digits
    e == 0 ? mant : "$mant\\times10^{$e}"
end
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

# ---------------------------------------------------------------------------- lambda_2, prop:Fn-all-n
# exact rationals from the decimal strings of the deposit, so that the comparisons below are exact
function exact(s::AbstractString)
    m = match(r"^([+-]?)(\d*)\.?(\d*)(?:[eE]([+-]?\d+))?$", strip(s))
    m === nothing && error("not a decimal: $s")
    q = parse(BigInt, m[2] * m[3] * (isempty(m[2] * m[3]) ? "0" : "")) // big(10)^length(m[3])
    m[4] === nothing || (q *= (big(10) // 1)^parse(Int, m[4]))
    m[1] == "-" ? -q : q
end
ucol(name) = [exact(r[cols[name]]) for r in sd[2:end]]
upq(q::Rational) = BigFloat(q, RoundUp)
dnq(q::Rational) = BigFloat(q, RoundDown)
λq = abs.(ucol("lambda_mid")); rq = ucol("lambda_rad"); eq = ucol("P1_rad_L"); ellq = abs.(ucol("ell1_mid"))
# the centre of lambda_2 truncated to NDEC decimal places, as Theorem thm:main-gkw prints it
const NDEC = 300
trunc_err = let x = λq[2]
    x - floor(x * big(10)^NDEC) // big(10)^NDEC
end
trunc_err + rq[2] < 1 // big(10)^NDEC || error("|lambda_2 - truncation| + r_2 >= 10^-$NDEC")
# theta = |lambda_2| + r_2 and the hypothesis of prop:Fn-all-n, exactly
θq = λq[2] + rq[2]
all(j -> λq[j] + rq[j] <= θq, 2:N) || error("|lambda_j| + r_j > theta for some j >= 2")
# ||P_hat_j 1|| = |ell_j(1)| ||v_hat_j||, from the coefficients of the deposit rounded outward
vnorm = setrounding(BigFloat, RoundUp) do
    [sqrt(sum(nextfloat(abs(v))^2 for v in view(d.V, :, j))) for j in 1:N]
end
function E(n0)
    setrounding(BigFloat, RoundUp) do
        sqrtpi = sqrt(BigFloat(pi, RoundUp))
        s = zero(BigFloat)
        for j in 2:N
            ratio = upq(λq[j] + rq[j]) / dnq(θq)
            P1 = upq(ellq[j]) * vnorm[j]
            s += ratio^(n0 - 1) * (upq(rq[j]) * (P1 + upq(eq[j])) + upq(λq[j]) * upq(eq[j]) / n0)
        end
        sqrtpi * s
    end
end
const N0 = 8           # the n_0 from which the bound of prop:Fn-all-n is that of the second mode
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
    "rump_ndiscs" => string(length(dctr)), "rump_rmax" => up(maximum(drad), 3),
    "etaG" => up(cert.sc.etaG, 3), "sigma11_lo" => down(cert.chk.minσ11, 3),
    "ndec" => string(NDEC), "trunc_err" => up(upq(trunc_err), 5), "rlam_2" => up(rlam[2], 7),
    "theta" => fixed_up(upq(θq), 7), "E_1" => up(E(1), 7), "n0" => string(N0), "E_n0" => up(E(N0), 7),
    # sqrt(pi) ||R_N(n)|| <= tail_bound(d, n) = sqrt(pi) C rho^(n+1), so the coefficient of rho^(n-1)
    "tail_coef" => up(tail_bound(d, 1), 3),
    "provenance" => join(["% GKWExperiments $COMMIT$(DIRTY ? " (dirty)" : ""), on $HOST, $(now())",
        "% from the deposit $DEP: " * strip(first(filter(l -> occursin("GKWExperiments", l), hdr)), ['#', ' ']),
        (haskey(rec, "ks") ? "% k_s, dim Q and alpha from its summary record" : "% and k_s, dim Q, alpha") *
        ", the count of the compression from the run directory $RUNDIR"], "\n"))
txt = read(TEMPLATE, String)
for (k, v) in vals
    global txt = replace(txt, "{{$k}}" => v)
end
occursin(r"\{\{[A-Za-z_0-9]+\}\}", txt) && error("a placeholder is left: $(match(r"\{\{[A-Za-z_0-9]+\}\}", txt).match)")
write(joinpath(OUT, "data", "numerical_results_subsections.tex"), txt)

# ---------------------------------------------------------------------------- figures
# F_n^{(j0)} at x = i/128 from the deposit (gkw_Fn_values.tsv, enclosures written by the run)
fv = rows(dep("gkw_Fn_values.tsv"))[2:end]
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
