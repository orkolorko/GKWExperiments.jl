# M_A >= sup_{|z|=R} ||(zI - A_K)^{-1}|| for a finished run of gkw_spectrum.jl, read off the saved
# exterior count: the run's check_circle on |z| = R holds a certified lower bound `floor` of
# sigma_min(A_K - z) on the whole circle (not only at the samples), so M_A = 1/floor, rounded up.
# Runs from before gkw_spectrum.jl recorded M_A itself.
#
#   julia +1.12 --project=. examples/gkw_spectrum_MA.jl <run directory name under GKW_Data>
#
# Output: <run>/data/gkw_spectrum_MA.summary.<host>.tsv (CertifiedRecords) and its Manifest.

using GKWExperiments, BallArithmetic, CertifiedPseudospectra, CertifiedRecords
using Printf, Serialization

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const T0 = time()
length(ARGS) == 1 || error("usage: $SCRIPT.jl <run directory name under GKW_Data>")
const RUN = joinpath(homedir(), "ResearchData", "GKW_Data", ARGS[1])
const LOGFILE = joinpath(RUN, "gkw_spectrum.$(split(ARGS[1], '.')[end]).log")

# the k_s the depth search settled on, from the run's log (its last such line)
ksline = filter(l -> occursin("# depth search: ks = ", l), readlines(LOGFILE))
isempty(ksline) && error("$LOGFILE: no depth search line")
const KS = parse(Int, match(r"ks = (\d+)", last(ksline)).captures[1])
const STAGE = joinpath(RUN, "bulk", "cert_ks$KS.jls")

c = deserialize(STAGE)
chk = c.chk
(c.ok && chk.ok && chk.region === :exterior && iszero(chk.center)) ||
    error("$STAGE: the exterior check did not pass")
R = chk.radius
M_A = Float64(1 / big(chk.floor), RoundUp)

header = run_header(GKWExperiments, "examples/$SCRIPT.jl"; run = ARGS[1], stage = basename(STAGE),
    KS)
println(header)
@printf("|z| = R = %.6e (k_s = %d, %d eigenvalues outside): floor of sigma_min(A_K - z) >= %.6e\n",
    Float64(R), KS, c.count, chk.floor)
@printf("M_A = sup ||(z - A_K)^{-1}|| <= %.6e\n", M_A)

rec = joinpath(RUN, "data", "$SCRIPT.summary.$HOST.tsv")
isfile(rec) && rm(rec)
open_record(rec, header * @sprintf("# wall clock %.1f s\n", time() - T0), SUMMARY_COLUMNS;
    dataverse_safe = false)
for r in (summary_row("R_exterior", "exact", Float64(R)),
          summary_row("count_outside_R", "count", c.count),
          summary_row("sigma_min_floor", "lower", chk.floor),
          summary_row("M_A", "upper", M_A))
    append_record(rec, r)
end
println("record: $rec")
println("environment: ", save_environment(rec))
