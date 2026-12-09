# LPPinv.jl — Linear Programming via Regularized Least Squares

**Linear Programming via Regularized Least Squares (LPPinv)** is a two-step estimation method that reformulates linear programs as structured least-squares problems. It is based on the [Convex Least Squares Programming (CLSP)](https://github.com/econcz/CLSPModels.jl) framework (Julia package [CLSPModels.jl](https://github.com/econcz/CLSPModels.jl)).

LPPinv solves linear inequality, equality and bound constraints in two steps: (1) a pseudoinverse projection of a canonical constraint system, with the bounds on the variables and the signs of the inequality slacks enforced by bounded-variable least squares; (2) a convex-programming correction that selects, among the equally well-fitting solutions, the one closest to the pseudoinverse estimate in a Lasso, Ridge or Elastic Net sense.

LPPinv is intended for **underdetermined**, **ill-posed** and **infeasible** linear problems. An LP solver optimizes the objective `c` over the feasible set (and returns no solution if the constraints are infeasible); LPPinv fits the constraint rows and uses its norm criterion to select a solution. If the constraints are feasible (within the numerical rank of `A`; see [Limitations](@ref limitations)), LPPinv returns a feasible point (for the default α = 1, the one of minimum norm); if they are not, it returns the least-squares compromise between the constraint rows.

The objective `c` is accepted for compatibility with the Python package (and `scipy.optimize.linprog`) but is **not optimized**: LPPinv is not an LP solver (see [Example 1](@ref 1-lppinv-vs-an-lp-solver), [LPPinv versus an LP Solver](@ref lppinv-versus-an-lp-solver) and [Limitations](@ref limitations)).

Version 1.0.0 of LPPinv.jl is a port of version 3.1.0 of the R package [rlppinv](https://cran.r-project.org/package=rlppinv) to Julia, which implements the methodology of version 5.1.0 of the Python package [pylppinv](https://github.com/econcz/pylppinv) (based on pyclsp 5.1.0), on top of [CLSPModels.jl](https://github.com/econcz/CLSPModels.jl) 1.0.0; the [Julia-specific differences](@ref julia-specific-differences) are listed below. All calculations use `Float64` precision. Changes between versions are listed in [CHANGELOG.md](https://github.com/econcz/LPPinv.jl/blob/main/CHANGELOG.md).

## [Installation](@id installation)

```julia
using Pkg
Pkg.add("LPPinv")
```

The package requires Julia ≥ 1.10 and depends on [CLSPModels.jl](https://github.com/econcz/CLSPModels.jl) 1.0.0 (together with JuMP and the solvers OSQP, Clarabel and HiGHS, installed automatically). Example 1 also loads JuMP and HiGHS directly, which a project must add itself:

```julia
Pkg.add(["JuMP", "HiGHS"])
```

## [Quick Example](@id quick-example)

Each example below is self-contained; the output shown was produced by running it with LPPinv.jl 1.0.0 and CLSPModels.jl 1.0.0 (Julia 1.13.4, macOS arm64; the last digits of solver-dependent values may differ across platforms and solver versions). The Quick Example and Example 5 draw their random data with `Random.Xoshiro`, whose numbers differ from those of R and numpy, so they do not reproduce the numbers of the rlppinv and pylppinv READMEs (with the random data of R, LPPinv.jl reproduces the results of rlppinv, see the cross-check in [Julia-Specific Differences](@ref julia-specific-differences)). The outputs were produced with Julia 1.13; Julia's random-number streams can also differ between Julia versions (e.g. 1.10), so the random data, and the outputs that depend on them, can differ there as well. Examples 1–4 use no random data and reproduce the output of the corresponding rlppinv 3.1.0 examples up to rounding-level digits and Julia's printing (Example 1 solves the LP with JuMP and HiGHS).

```julia
using LPPinv, CLSPModels, Random, Printf

# LPRLS/QPRLS, based on an underdetermined problem with x ≥ 0

rng      = Xoshiro(123456789)

# sample (dataset): underdetermined LP/QP matrices and right-hand sides
# that may be inconsistent with them
A_ub     = randn(rng, 50, 500)
A_eq     = randn(rng, 25, 500)
b_ub     = randn(rng, 50)
b_eq     = randn(rng, 25)
model    = lppinv(
               A_ub = A_ub, A_eq = A_eq, b_ub = b_ub, b_eq = b_eq,
               non_negative = true,      # x ≥ 0 (default)
               r = 1,                    # a solution without refinement
               alpha = 1.0               # unique, minimum-norm (α = 1)
           )

# results
x        = vec(model.x)
s        = model.y                       # slacks of the A_ub rows
println("status: ", model.status["step1"], " / ", model.status["final"])
println("x hat: min = ", round(minimum(x); digits = 4), "  max = ",
        round(maximum(x); digits = 4),
        "  zeros = ", count(==(0), x), " of ", length(x))
println("slacks: min = ", round(minimum(s); digits = 4))
@printf("rho = %.1e  residual = %.1e\n", model.rho, model.residual)
@printf("max(A_ub * x - b_ub) = %.1e\n", maximum(A_ub * x .- b_ub))
@printf("max|A_eq * x - b_eq| = %.1e\n", maximum(abs.(A_eq * x .- b_eq)))

display(summary(model))
```

Output:

```text
status: converged / optimal
x hat: min = 0.0  max = 0.1052  zeros = 257 of 500
slacks: min = 0.0
rho = 4.3e-15  residual = 5.9e-15
max(A_ub * x - b_ub) = 2.7e-15
max|A_eq * x - b_eq| = 2.4e-15
Estimator Configuration:
  Generalized inverse:   Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               true
  Regularization (α):           1.0000
  Bounds (x):                 [0, inf]
  Slack sign (S ≥ 0):             true
  Column scaling:                false
  Fixed variables:                 336

Numerical Stability:
  kappaC:                       2.2108
  kappaB:                       1.0000
  kappaA:                       2.2108
  rank:                             75

Goodness of Fit:
  r2_partial:                      NaN
  nrmse:                     7.601e-16
  nrmse_partial:                   NaN
  z_lower:        min= 0.000e+00  max=    0.1052  mean=    0.0149  sd=    0.0226
  z_upper:        min= 0.000e+00  max=    0.1052  mean=    0.0149  sd=    0.0226
  x_lower:        min= 0.000e+00  max=    0.1052  mean=    0.0162  sd=    0.0233
  x_upper:        min= 0.000e+00  max=    0.1052  mean=    0.0162  sd=    0.0233
  y_lower:        min= 0.000e+00  max=    0.0174  mean=    0.0026  sd=    0.0043
  y_upper:        min= 0.000e+00  max=    0.0174  mean=    0.0026  sd=    0.0043
```

The constraints are feasible (ρ ≈ 0): the estimate satisfies `A_ub`·x ≤ `b_ub` and `A_eq`·x = `b_eq` up to rounding, with x ≥ 0 and s ≥ 0 enforced exactly. Among the feasible points, Step 2 (α = 1) returns the one with the smallest ‖x‖² + ‖s‖². *Fixed variables* counts the components of z = (x, s) in the final working set of Step 1 (see *Working set* in [The Estimator](@ref the-estimator)), which need not coincide with the zeros of the final x.

The goodness-of-fit statistics of the summary refer to the constraint rows (there are no model rows, so `r2_partial` and `nrmse_partial` are `NaN`).

## Contents

```@contents
Pages = ["method.md", "examples.md", "reference.md", "troubleshooting.md", "versions.md", "citing.md", "api.md"]
Depth = 1
```
