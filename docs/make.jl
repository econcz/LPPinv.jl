using Documenter
using LPPinv

makedocs(;
    sitename = "LPPinv.jl",
    authors = "Ilya Bolotov",
    modules = [LPPinv],
    repo = Remotes.GitHub("econcz", "LPPinv.jl"),
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://econcz.github.io/LPPinv.jl",
        edit_link = "main",
        size_threshold = 400 * 2^10,
    ),
    pages = [
        "Home" => "index.md",
        "How LPPinv Works" => "method.md",
        "Examples" => "examples.md",
        "User Reference" => "reference.md",
        "Troubleshooting and Limitations" => "troubleshooting.md",
        "Differences and Changes" => "versions.md",
        "Citing and License" => "citing.md",
        "API" => "api.md",
    ],
    checkdocs = :exports,
)

deploydocs(;
    repo = "github.com/econcz/LPPinv.jl",
    devbranch = "main",
)
