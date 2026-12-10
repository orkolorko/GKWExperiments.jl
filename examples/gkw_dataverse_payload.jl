# The payload of a new version of the Dataverse deposit doi:10.7910/DVN/HKM3Y2, from a finished
# run of gkw_spectrum.jl: the files of schema gkw-certified/2 under the names GKWData reads, the
# expansion and circle files, the summary record with its environment, the two run logs, a
# README.md and MANIFEST.sha256 (CertifiedRecords.write_payload). Nothing is computed and nothing
# is uploaded: every file is a byte copy of one the run wrote, checked by its SHA-256.
#
# checked: adaptive_arcs! (BallArithmetic.CertifScripts) -- it refines a cover of arcs with an
# evaluator; this script computes no arc and copies the files in which gkw_spectrum.jl recorded them.
#
#   julia +1.12 --project=. examples/gkw_dataverse_payload.jl <run> <payload>
#
# <run> is a run directory under ~/ResearchData/GKW_Data (gkw_spectrum.K2048.N100.nighthawk) whose
# first run wrote the eigenvectors and duals and whose last continue run wrote the rest; <payload>
# is the directory written, under the same parent. Output: <payload>/, and in <run>
# gkw_dataverse_payload.<host>.log and the README as gkw_dataverse_payload.README.<host>.md.

using GKWExperiments, CertifiedRecords
using Printf

const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
length(ARGS) == 2 || error("usage: $SCRIPT.jl <run> <payload>")
const ROOT = joinpath(homedir(), "ResearchData", "GKW_Data")
const RUN = joinpath(ROOT, ARGS[1])
const DD = joinpath(RUN, "data")
const PAYLOAD = joinpath(ROOT, ARGS[2])
isdir(DD) || error("no $DD")

const LOG = open(joinpath(RUN, "$SCRIPT.$HOST.log"), "w")
say(args...) = (println(LOG, args...); println(args...); flush(LOG); flush(stdout))
say(run_header(GKWExperiments, "examples/$SCRIPT.jl"; run = ARGS[1], payload = ARGS[2]))

data(f) = (p = joinpath(DD, f); isfile(p) ? p : error("no $p"))
# the environment saved beside the summary by the last continue run: the latest timestamp
const ENVFILE = data(last(sort(filter(f -> startswith(f, "gkw_spectrum.summary.continue.$HOST.") &&
    endswith(f, ".Manifest.toml"), readdir(DD)))))
const SCRATCH_ENV = data(only(filter(f -> startswith(f, "gkw_spectrum.summary.$HOST.") &&
    endswith(f, ".Manifest.toml"), readdir(DD))))
const SCRATCH_LOG = joinpath(RUN, "stdout.$HOST.log")
# the last continue run's log: the one named by the commit in the spectral data's run header
first_comment(f, prefix) = first(l for l in eachline(f) if startswith(l, prefix))
const CONT_COMMIT = split(first_comment(data("gkw_spectral_data.gkw_spectrum.continue.$HOST.tsv"),
    "# GKWExperiments "))[3][1:7]
const CONT_LOG = joinpath(RUN, "stdout.continue.$CONT_COMMIT.$HOST.log")

# (name in the deposit, local file, what it holds)
const FILES = [
    ("gkw_spectral_data.tsv", data("gkw_spectral_data.gkw_spectrum.continue.$HOST.tsv"),
        "eigenvalues, isolation circles and error bounds, one row per j"),
    ("gkw_eigenvectors.tsv", data("gkw_eigenvectors.gkw_spectrum.$HOST.tsv"),
        "coefficients of the computed eigenvectors"),
    ("gkw_duals.tsv", data("gkw_duals.gkw_spectrum.$HOST.tsv"),
        "coefficients of the computed duals"),
    ("gkw_tail.tsv", data("gkw_tail.gkw_spectrum.continue.$HOST.tsv"),
        "bound of the remainder of the expansion"),
    ("gkw_Fn_error.tsv", data("gkw_Fn_error.gkw_spectrum.continue.$HOST.tsv"),
        "error of the expansion of the distribution functions"),
    ("gkw_Fn_values.tsv", data("gkw_Fn_values.gkw_spectrum.continue.$HOST.tsv"),
        "enclosures of the distribution functions at x = i/128"),
    ("gkw_circle_samples.tsv", data("gkw_circle_samples.gkw_spectrum.continue.$HOST.tsv"),
        "every point evaluated on every certified circle"),
    ("gkw_circle_arcs.tsv", data("gkw_circle_arcs.gkw_spectrum.continue.$HOST.tsv"),
        "every arc tested on every certified circle"),
    ("gkw_spectrum_summary.tsv", data("gkw_spectrum.summary.continue.$HOST.tsv"),
        "the summary record of the second run (CertifiedRecords)"),
    ("gkw_spectrum_run2.Manifest.toml", ENVFILE,
        "the Julia environment of the second run"),
    ("gkw_spectrum_run1.Manifest.toml", SCRATCH_ENV,
        "the Julia environment of the first run"),
    ("gkw_certification_log_run1.txt", SCRATCH_LOG,
        "output of the first run"),
    ("gkw_certification_log_run2.txt", CONT_LOG,
        "output of the second run"),
]

# the first lines of a run log (driver, commit, threads, parameters) and its wall clock
function run_lines(f)
    ls = readlines(f)
    i = findfirst(l -> startswith(l, "# examples/"), ls)
    w = findlast(l -> startswith(l, "# wall clock"), ls)
    return vcat(ls[i:i+2], ls[w])
end

# README: the schema description up to its list of other files, the files of this version, the
# two runs, and the account of the first deposit
schema = read(joinpath(pkgdir(GKWExperiments), "docs", "src", "data_schema.md"), String)
schema = replace(schema, "(see [Data](data.md))" =>
    "(see the package [GKWExperiments.jl](https://github.com/orkolorko/GKWExperiments.jl), " *
    "`download_certified_data` and `load_spectral_data`)")
head, rest = split(schema, "\n## Other files\n")
firstdeposit = "## The first deposit" * split(rest, "## The first deposit")[2]

readme = IOBuffer()
print(readme, head)
println(readme, "\n## Files of this version\n")
println(readme, "| file | bytes | holds |\n|---|---|---|")
for (n, f, d) in FILES
    println(readme, "| `$n` | $(filesize(f)) | $d |")
end
println(readme, "\n`MANIFEST.sha256` gives the SHA-256 of every file above; `sha256sum -c MANIFEST.sha256` ",
    "checks them in the directory that holds them.")
println(readme, "\n## The runs\n")
println(readme, "Both runs are of `examples/gkw_spectrum.jl` of GKWExperiments.jl, and both ",
    "headers say `mode = continue`. The first loaded the assembled matrix, saved before it, and ",
    "computed every other stage, saving each: the Ritz values, the discs, the eigenvectors and the ",
    "duals, which it wrote. The second loaded those stages, certified every circle again recording ",
    "each sample and arc, certified the eigenpairs again from the same vectors (their midpoints ",
    "agree entry by entry with the first run's) and wrote the other files. The first lines of ",
    "their logs and their wall clocks:\n")
for (label, f) in (("First run", SCRATCH_LOG), ("Second run", CONT_LOG))
    println(readme, "$label:\n\n```")
    foreach(l -> println(readme, l), run_lines(f))
    println(readme, "```\n")
end
println(readme, "The headers of `gkw_eigenvectors.tsv` and `gkw_duals.tsv` name commit ",
    "`f6584762`, which that run read when it wrote them; the run started from commit `3e314d3`, ",
    "as its log says.\n")
print(readme, firstdeposit)
readme_file = joinpath(RUN, "$SCRIPT.README.$HOST.md")
write(readme_file, take!(readme))

out = write_payload(PAYLOAD, [(path = f, directory = "", name = n) for (n, f, _) in FILES];
    readme = readme_file)
say("payload: $PAYLOAD")
for k in sort(collect(keys(out.sha)))
    say(@sprintf("  %-36s %12d  %s", k, filesize(joinpath(PAYLOAD, k)), out.sha[k]))
end
isempty(out.extra) || say("files in the payload that the deposit does not hold: ", join(out.extra, ", "))

# the payload reads back through GKWData
sd = load_spectral_data(PAYLOAD; precision = 1024)
say("load_spectral_data: N = $(length(sd.lambda)), is_certified_data = $(is_certified_data(sd))")
close(LOG)
