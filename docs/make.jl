@info "build started."
using Documenter
using TDAPersistenceDiagrams
ENV["GKSwstype"] = "100"

include("site.jl")

repo = "github.com/JuliaTDA/PersistenceDiagrams.jl"
branch = "master"
publish = get(ENV, "CI", "false") == "true" || get(ENV, "JULIATDA_DOCS_DEPLOY", "false") == "true"
previews = false
format = julia_tda_format(repo, branch, "Match topological features, measure distances between shapes and turn persistence diagrams into features for learning."; publish, previews)

makedocs(;
    root=@__DIR__,
    sitename="TDAPersistenceDiagrams.jl",
    format,
    pages =[
        "Home" => "index.md",
        "Where does a disappearing loop go?" => "compare_shapes.md",
        "Basics" => "basics.md",
        "Distances and Matchings" => "distances.md",
        "Kernels" => "kernels.md",
        "Diagram averaging" => "means.md",
        "Vectorization" => "vectorization.md",
        "Additional descriptors" => "descriptors.md",
        "MLJ Models" => "mlj.md",
        "Validation and benchmarks" => "validation.md",
    ],
    doctest=false, # Doctests are run as part of testing -- no need to run them twice.
)

build = joinpath(@__DIR__, "build")
finish_julia_tda_docs(build)

if format.deploy_decision.all_ok
    DocumenterVitepress.deploydocs(; root=@__DIR__, repo, target=build, devbranch=branch, push_preview=previews)
end
