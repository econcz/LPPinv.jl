# LPPinv.jl — Linear Programming via Regularized Least Squares

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://econcz.github.io/LPPinv.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://econcz.github.io/LPPinv.jl/dev/)
[![CI](https://github.com/econcz/LPPinv.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/econcz/LPPinv.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/econcz/LPPinv.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/econcz/LPPinv.jl)

**Linear Programming via Regularized Least Squares (LPPinv)** is a two-step estimation method that reformulates linear programs as structured least-squares problems. It is based on the [Convex Least Squares Programming (CLSP)](https://github.com/econcz/CLSPModels.jl) framework (Julia package [CLSPModels.jl](https://github.com/econcz/CLSPModels.jl)).

LPPinv solves linear inequality, equality and bound constraints in two steps: (1) a pseudoinverse projection of a canonical constraint system, with the bounds on the variables and the signs of the inequality slacks enforced by bounded-variable least squares; (2) a convex-programming correction that selects, among the equally well-fitting solutions, the one closest to the pseudoinverse estimate in a Lasso, Ridge or Elastic Net sense.

LPPinv is intended for **underdetermined**, **ill-posed** and **infeasible** linear problems. An LP solver optimizes the objective `c` over the feasible set (and returns no solution if the constraints are infeasible); LPPinv fits the constraint rows and uses its norm criterion to select a solution. If the constraints are feasible (within the numerical rank of `A`; see [Limitations](https://econcz.github.io/LPPinv.jl/stable/troubleshooting/#limitations)), LPPinv returns a feasible point (for the default α = 1, the one of minimum norm); if they are not, it returns the least-squares compromise between the constraint rows.

The objective `c` is accepted for compatibility with the Python package (and `scipy.optimize.linprog`) but is **not optimized**: LPPinv is not an LP solver (see [Example 1](https://econcz.github.io/LPPinv.jl/stable/examples/#1-lppinv-vs-an-lp-solver), [LPPinv versus an LP Solver](https://econcz.github.io/LPPinv.jl/stable/method/#lppinv-versus-an-lp-solver) and [Limitations](https://econcz.github.io/LPPinv.jl/stable/troubleshooting/#limitations)).

Version 1.0.0 of LPPinv.jl is a port of version 3.1.0 of the R package [rlppinv](https://cran.r-project.org/package=rlppinv) to Julia, which implements the methodology of version 5.1.0 of the Python package [pylppinv](https://github.com/econcz/pylppinv) (based on pyclsp 5.1.0), on top of [CLSPModels.jl](https://github.com/econcz/CLSPModels.jl) 1.0.0; the [Julia-specific differences](https://econcz.github.io/LPPinv.jl/stable/versions/#julia-specific-differences) are listed in the documentation. All calculations use `Float64` precision. Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

The same estimator is available in R ([rlppinv](https://cran.r-project.org/package=rlppinv)), Python ([pylppinv](https://github.com/econcz/pylppinv)), MATLAB ([mlppinv](https://github.com/econcz/mlppinv), which needs the Optimization Toolbox only for α < 1, and [mlppinvl2](https://github.com/econcz/mlppinvl2) for α = 1 without it) and Stata ([`lppinv`](https://github.com/econcz/stata-lppinv), which calls pylppinv, and [`lppinvl2`](https://github.com/econcz/stata-lppinvl2), a Mata port for α = 1). They follow the same methodology, and their READMEs and help files contain similar examples with their output (examples with random data differ by the random-number generator).

## Installation

```julia
using Pkg
Pkg.add("LPPinv")
```

Alternatively, run `conda install -c ilyabolotov julia-lppinv`, start Julia from that environment and add the source to your project:

```julia
using Pkg
p = joinpath(ENV["CONDA_PREFIX"], "share", "julia", "clsp")
Pkg.develop([PackageSpec(path = joinpath(p, x)) for x in ["CLSPModels", "LPPinv"]])
```

The package requires Julia ≥ 1.10 and depends on [CLSPModels.jl](https://github.com/econcz/CLSPModels.jl) 1.0.0 (together with JuMP and the solvers OSQP, Clarabel and HiGHS, installed automatically). Example 1 also loads JuMP and HiGHS directly, which a project must add itself:

```julia
Pkg.add(["JuMP", "HiGHS"])
```

## Documentation

The [development documentation](https://econcz.github.io/LPPinv.jl/dev/) follows `main`. The [stable documentation](https://econcz.github.io/LPPinv.jl/stable/) covers the latest release:

- [How LPPinv Works](https://econcz.github.io/LPPinv.jl/stable/method/)
- [Examples](https://econcz.github.io/LPPinv.jl/stable/examples/)
- [User Reference](https://econcz.github.io/LPPinv.jl/stable/reference/)
- [Troubleshooting and Limitations](https://econcz.github.io/LPPinv.jl/stable/troubleshooting/)
- [Differences and Changes](https://econcz.github.io/LPPinv.jl/stable/versions/)
- [Citing and License](https://econcz.github.io/LPPinv.jl/stable/citing/)
- [API](https://econcz.github.io/LPPinv.jl/stable/api/) (docstrings)

## Citing

If you use LPPinv in your work, please cite the method:

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used (`pkgversion(LPPinv)`):

LPPinv.jl, version 1.0.0: Linear Programming via Regularized Least Squares [Julia package]. [https://github.com/econcz/LPPinv.jl](https://github.com/econcz/LPPinv.jl)

```bibtex
@article{bolotov2025clsp,
  author  = {Bolotov, I.},
  title   = {{CLSP}: Linear Algebra Foundations of a Modular Two-Step Convex
             Optimization-Based Estimator for Ill-Posed Problems},
  journal = {Mathematics},
  year    = {2025},
  volume  = {13},
  number  = {21},
  pages   = {3476},
  doi     = {10.3390/math13213476}
}

@manual{lppinvjl,
  title   = {{LPPinv.jl}: Linear Programming via Regularized Least Squares},
  note    = {Julia package version 1.0.0},
  url     = {https://github.com/econcz/LPPinv.jl}
}
```

## License
MIT License — see the [LICENSE](LICENSE) file.
