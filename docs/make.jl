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
        "Discretization" => "discretization.md",
        "Certification Pipeline" => "certification_pipeline.md",
        "Certification Results" => "certification_results.md",
        "Explore online" => "explore.md",
    ],
)

deploydocs(;
    repo="github.com/orkolorko/GKWExperiments.jl",
    devbranch="main",
    push_preview=true,
)
