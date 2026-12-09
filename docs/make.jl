using GKWExperiments
using Documenter

# The "Explore online" page reads the low-precision data in data/web/
# (written by scripts/export_web_data.jl); copy it next to the page assets.
let src = joinpath(@__DIR__, "..", "data", "web"), dst = joinpath(@__DIR__, "src", "assets", "gkw-data")
    mkpath(dst)
    for f in readdir(src)
        endswith(f, ".tsv") && cp(joinpath(src, f), joinpath(dst, f); force=true)
    end
end

DocMeta.setdocmeta!(GKWExperiments, :DocTestSetup, :(using GKWExperiments); recursive=true)

makedocs(;
    modules=[GKWExperiments],
    authors="Isaia Nisoli",
    sitename="GKWExperiments.jl",
    warnonly=[:missing_docs],
    format=Documenter.HTML(;
        canonical="https://orkolorko.github.io/GKWExperiments.jl",
        edit_link="main",
        assets=["assets/explore.css", "assets/explore.js"],
    ),
    pages=[
        "Home" => "index.md",
        "Explore online" => "explore.md",
        "Data" => "data.md",
        "Data format" => "data_schema.md",
        "Discretization" => "discretization.md",
        "Certification pipeline" => "certification_pipeline.md",
        "Early K = 64 results" => "certification_results.md",
        "API reference" => "api.md",
        "How to cite" => "citing.md",
    ],
)

deploydocs(;
    repo="github.com/orkolorko/GKWExperiments.jl",
    devbranch="main",
    push_preview=true,
)
