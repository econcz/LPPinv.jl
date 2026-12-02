# LPPinv.jl — Linear Programming via Regularized Least Squares

**Linear Programming via Regularized Least Squares (LPPinv)** is a two-step estimation method that reformulates linear programs as structured least-squares problems. Based on the [Convex Least Squares Programming (CLSP)](https://github.com/econcz/CLSP.jl "Convex Least Squares Programming") framework (Julia package [CLSP.jl](https://github.com/econcz/CLSP.jl)), LPPinv solves linear inequality, equality and bound constraints by (1) constructing a canonical constraint system and computing a pseudoinverse projection, enforcing the bounds on the variables and the signs of the inequality slacks by bounded-variable least squares, followed by (2) a convex-programming correction stage that selects, among the equally well-fitting solutions, the one closest to the pseudoinverse estimate in a Lasso, Ridge or Elastic Net sense.
LPPinv is intended for **underdetermined**, **ill-posed** and **infeasible** linear problems. An LP solver optimizes the objective `c` over the feasible set (and returns no solution if the constraints are infeasible); LPPinv fits the constraint rows and uses its norm criterion to select a solution: if the constraints are feasible (within the numerical rank of `A`; see Limitations), LPPinv returns a feasible point (for the default α = 1, the one of minimum norm); if they are not, it returns the least-squares compromise between the constraint rows. Please note that the objective `c` is accepted for compatibility with the Python package (and `scipy.optimize.linprog`) but is **not optimized**: LPPinv is not an LP solver (see [Example 1](#1-lppinv-vs-an-lp-solver) and [Limitations](#limitations)).

Version 1.0.0 of LPPinv.jl is a port of version 3.0.0 of the R package [rlppinv](https://cran.r-project.org/package=rlppinv) to Julia, which implements the methodology of version 5.0.0 of the Python package [pylppinv](https://github.com/econcz/pylppinv), on top of [CLSP.jl](https://github.com/econcz/CLSP.jl) 1.0.0; the [Julia-specific differences](#julia-specific-differences) are listed below. All calculations use `Float64` precision. Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

## Contents

- [Installation](#installation)
- [How LPPinv Works](#how-lppinv-works): [The Canonical Form](#the-canonical-form), [Step 1](#step-1-bounded-least-squares), [Step 2](#step-2-convex-correction)
- [Quick Example](#quick-example)
- [Examples](#examples):
  [1. LPPinv vs. an LP Solver](#1-lppinv-vs-an-lp-solver),
  [2. Infeasible Constraints: Soft Rows](#2-infeasible-constraints-soft-rows),
  [3. Bounds and Slack Signs](#3-bounds-and-slack-signs),
  [4. Step 2 and α](#4-step-2-and-α),
  [5. Reading the Results](#5-reading-the-results)
- [User Reference](#user-reference)
- [Warnings and Troubleshooting](#warnings-and-troubleshooting)
- [Limitations](#limitations)
- [Julia-Specific Differences](#julia-specific-differences)
- [What's New in 1.0.0](#whats-new-in-100)
- [Citing](#citing)
- [Acknowledgements](#acknowledgements) · [Bibliography](#bibliography) · [License](#license)

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/econcz/CLSP.jl")
Pkg.add(url = "https://github.com/econcz/LPPinv.jl")
```

The package requires Julia ≥ 1.10 and CLSP.jl 1.0.0 (with JuMP, OSQP, Clarabel and HiGHS, installed automatically).

## How LPPinv Works

### The Canonical Form

`lppinv()` accepts the constraints of a linear program: `A_ub`·x ≤ `b_ub`, `A_eq`·x = `b_eq` and `bounds` on x. Each inequality row receives a slack variable s ≥ 0, and the constraints are written as one linear system in the canonical form of CLSP:

```text
A z = b,      A = [ A_ub  I ]      z = [ x ]      b = [ b_ub ]
                  [ A_eq  0 ]          [ s ]          [ b_eq ]

lb ≤ x ≤ ub   (bounds, x ≥ 0 by default),      s ≥ 0   (slack_sign = true)
```

In the notation of CLSP.jl, LPPinv solves a general problem (`problem = ""`) with `C` = [`A_ub`; `A_eq`], `S` = [I; 0] (S_ii = +1 encodes "≤"), no model rows (`M`), `bounds` on x and `slack_sign = true`. Rows with `b_ub` = `Inf` impose no restriction and are dropped together with their slacks; `b_ub` = `-Inf` (no x satisfies the row) and an infinite `b_eq` throw an `LPPinvError`. x is returned as `model.x` and s as `model.y`. The bounds and the signs of the slacks are passed to CLSP.jl and enforced exactly in both steps (as in pylppinv 5.0.0; earlier versions of pylppinv and rlppinv appended the bounds as additional constraint rows and replaced out-of-bound values by `replace_value` afterwards).

Please note that the rows of `A` are fitted *in least squares*, as in CLSP.jl: if the constraints are feasible within the numerical rank of `A`, they are met (up to the numerical tolerance); if they are infeasible, the misfit of the rows is traded off in least squares. An inequality row is free on its feasible side (its slack s ≥ 0 absorbs the difference) and a least-squares row on its infeasible side (s = 0); an equality row is a least-squares row. Only the bounds on x and the signs of the slacks are hard restrictions.

### Step 1: Bounded Least Squares

Step 1 of CLSP computes the unbounded estimate zhat0 = `A`_k⁺`b` (`model.zhat0`) from one SVD of `A` (`A`_k is `A` with the singular values below the cutoff `rcond` set to zero) and solves the bounded least-squares problem

```text
zhat ∈ argmin ‖b − A_k z‖₂   subject to   lb ≤ x ≤ ub,   s ≥ 0
```

by bounded-variable least squares (Lawson–Hanson, Stark–Parker), verified by the full KKT conditions, with a bounded least-squares fallback solved by Clarabel (`model.zhat`, `model.status["step1"]`). The smallest residual norm ρ = ‖`b` − `A`_k·zhat‖₂ (`model.rho`) is 0 if the constraints are feasible (within the numerical range of `A`) and positive otherwise, i.e. ρ measures the infeasibility of the constraint system. The variables in the final working set of Step 1, i.e. fixed at a bound by the active-set method, are reported in `model.fixed` (over z, i.e. x followed by s). See the [CLSP.jl README](https://github.com/econcz/CLSP.jl "Convex Least Squares Programming") for the details of the algorithm.

### Step 2: Convex Correction

If `final = true` (the default), Step 2 of CLSP keeps the fitted vector w* = `A`_k·zhat fixed and selects

```text
z* = argmin (1 − α)‖z − zhat0‖₁ + α‖z − zhat0‖₂²   subject to   A_k z = w*,   lb ≤ x ≤ ub,   s ≥ 0
```

All α attain the same residual ρ; α only selects among the equally well-fitting solutions. For α = 1 (Ridge, the default), z* is the minimum-norm point (x, s), i.e. the point with the smallest ‖x‖² + ‖s‖² among all bounded least-squares solutions: for feasible constraints, the feasible point of minimum norm. For α = 0 (Lasso) and 0 < α < 1 (Elastic Net), z* minimizes the L1 or mixed distance to zhat0. The solution is verified (`model.status["final"]`); if the solver fails, z = zhat is returned with a warning.

## Quick Example

Each example below is self-contained; the output shown was produced by running it with LPPinv.jl 1.0.0 and CLSP.jl 1.0.0 (Julia 1.13.4, macOS arm64). The Quick Example and Example 5 draw their random data with `Random.Xoshiro`, so they differ from those of pylppinv and rlppinv; Examples 1–4 use no random data and reproduce the output of the corresponding pylppinv examples up to rounding-level digits (Example 1 solves the LP with JuMP and HiGHS instead of scipy's `linprog`).

```julia
using LPPinv, CLSP, Random, Printf

# LPRLS/QPRLS, based on an underdetermined problem with x ≥ 0

rng      = Xoshiro(123456789)

# sample (dataset)
A_ub     = randn(rng, 50, 500)                               # underdetermined LP/QP matrix
A_eq     = randn(rng, 25, 500)                               # underdetermined LP/QP matrix
b_ub     = randn(rng, 50)                                    # may be inconsistent with A_ub
b_eq     = randn(rng, 25)                                    # may be inconsistent with A_eq
model    = lppinv(
               A_ub = A_ub, A_eq = A_eq, b_ub = b_ub, b_eq = b_eq,
               non_negative = true,                          # x ≥ 0 (default)
               r = 1,                                        # a solution without refinement
               alpha = 1.0                                   # unique, minimum-norm (α = 1)
           )

# results
x        = vec(model.x)
s        = model.y                                           # slacks of the A_ub rows
println("status: ", model.status["step1"], " / ", model.status["final"])
println("x hat: min = ", round(minimum(x); digits = 4), "  max = ", round(maximum(x); digits = 4),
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
rho = 1.7e-14  residual = 2.0e-14
max(A_ub * x - b_ub) = 5.0e-15
max|A_eq * x - b_eq| = 4.7e-15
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
  nrmse:                     2.554e-15
  nrmse_partial:                   NaN
  z_lower:        min= 0.000e+00  max=    0.1052  mean=    0.0149  sd=    0.0226
  z_upper:        min= 0.000e+00  max=    0.1052  mean=    0.0149  sd=    0.0226
  x_lower:        min= 0.000e+00  max=    0.1052  mean=    0.0162  sd=    0.0233
  x_upper:        min= 0.000e+00  max=    0.1052  mean=    0.0162  sd=    0.0233
  y_lower:        min= 0.000e+00  max=    0.0174  mean=    0.0026  sd=    0.0043
  y_upper:        min= 0.000e+00  max=    0.0174  mean=    0.0026  sd=    0.0043
```

The constraints are feasible (ρ ≈ 0): the estimate satisfies `A_ub`·x ≤ `b_ub` and `A_eq`·x = `b_eq` up to rounding, with x ≥ 0 and s ≥ 0 enforced exactly. Among the feasible points, Step 2 (α = 1) returns the one with the smallest ‖x‖² + ‖s‖². *Fixed variables* counts the components of z = (x, s) at a bound at the end of Step 1, which need not coincide with the zeros of the final x. The goodness-of-fit statistics of `summary` refer to the constraint rows (there are no model rows, so `r2_partial` and `nrmse_partial` are `NaN`).

## Examples

### 1. LPPinv vs. an LP Solver

```julia
using LPPinv, JuMP, HiGHS, Printf

# LP: maximize x1 + 2 x2 subject to x1 + x2 ≤ 4, x1 - x2 ≤ 1, x1 + 3 x2 ≤ 9, x ≥ 0

c      = [-1.0, -2.0]                                        # the LP minimizes c'x
A_ub   = [1.0  1.0;
          1.0 -1.0;
          1.0  3.0]
b_ub   = [4.0, 1.0, 9.0]
lp     = Model(HiGHS.Optimizer); set_silent(lp)              # the LP optimum (a vertex)
@variable(lp, x[1:2] >= 0)
@constraint(lp, A_ub * x .<= b_ub)
@objective(lp, Min, c' * x)
optimize!(lp)
model  = lppinv(c = c, A_ub = A_ub, b_ub = b_ub)             # c is accepted, but not used

# results
x_lp   = value.(x)
x_hat  = vec(model.x)
println("HiGHS:  x = ", round.(x_lp; digits = 4), "  c'x = ", round(c' * x_lp; digits = 4))
println("lppinv: x = ", round.(x_hat; digits = 4), "  c'x = ", round(c' * x_hat; digits = 4))
println("slacks s = b_ub - A_ub * x: ", round.(vec(model.y); digits = 4))
@printf("rho = %.1e  status: %s\n", model.rho, model.status["final"])
```

Output:

```text
HiGHS:  x = [1.5, 2.5]  c'x = -6.5
lppinv: x = [2.0, 2.0]  c'x = -6.0
slacks s = b_ub - A_ub * x: [0.0, 1.0, 1.0]
rho = 2.0e-15  status: optimal
```

The LP solver returns the optimal vertex of the LP. `lppinv` ignores `c` and returns the feasible point with the smallest ‖x‖² + ‖s‖², which lies on the first constraint (s₁ = 0) but is not a vertex: a feasible, but not an optimal, solution of the LP. LPPinv is no substitute for an LP solver when the objective matters.

### 2. Infeasible Constraints: Soft Rows

```julia
using LPPinv, Printf

# Infeasible constraints: x1 + x2 ≤ 1 and x1 + x2 = 3, x ≥ 0

A_ub   = [1.0 1.0]
b_ub   = [1.0]
A_eq   = [1.0 1.0]
b_eq   = [3.0]
for weight in (1.0, 1.0e3)                                   # weight of the equality row
    model = lppinv(A_ub = A_ub, b_ub = b_ub, A_eq = weight * A_eq, b_eq = weight * b_eq)
    x     = vec(model.x)
    @printf("weight = %g: x = %s, x1 + x2 = %.4f, s = %.4f\n",
            weight, round.(x; digits = 4), sum(x), model.y[1])
    @printf("  rho = %.4f, residual = %.4f, step1 = %s, final = %s, kappaA = %.1f\n",
            model.rho, model.residual, model.status["step1"], model.status["final"],
            model.kappaA)
end
```

Output:

```text
weight = 1: x = [1.0, 1.0], x1 + x2 = 2.0000, s = 0.0000
  rho = 1.4142, residual = 1.4142, step1 = converged, final = optimal, kappaA = 3.2
weight = 1000: x = [1.5, 1.5], x1 + x2 = 3.0000, s = 0.0000
  rho = 2.0000, residual = 2.0000, step1 = converged, final = optimal, kappaA = 1414.2
```

No x satisfies both rows. With equal weights, both rows are least-squares rows on their violated sides (s = 0), and the estimate is the compromise x1 + x2 = 2 with ρ = √2. A large weight of a row (and its right-hand side) makes it nearly binding, at the cost of a larger κ(`A`); ρ then refers to the weighted system.

### 3. Bounds and Slack Signs

```julia
using LPPinv, Printf

# Bounds and slack signs: x1 + x2 + x3 ≤ 2, x1 - x3 = 0.5, x2 = 2.5 (infeasible for x ≥ 0)

A_ub   = [1.0 1.0 1.0]
b_ub   = [2.0]
A_eq   = [1.0 0.0 -1.0;
          0.0 1.0  0.0]
b_eq   = [0.5, 2.5]
for (label, kw) in [("x ≥ 0 (default)       ", (;)),
                    ("x2 ≤ 2, x3 = 0.25     ", (bounds = [(0, nothing), (0, 2), (0.25, 0.25)],)),
                    ("x ≥ 0, free slack     ", (slack_sign = false,)),
                    ("x unbounded, s ≥ 0    ", (non_negative = false,))]
    model = lppinv(; A_ub = A_ub, b_ub = b_ub, A_eq = A_eq, b_eq = b_eq, kw...)
    x     = vec(model.x)
    @printf("%s: x = %s, s = %7.4f, rho = %.4f\n", label, round.(x; digits = 4),
            model.y[1], model.rho)
    @printf("%24sA_ub * x = %.4f, A_eq * x = %s\n", "", (A_ub * x)[1],
            round.(A_eq * x; digits = 4))
end
```

Output:

```text
x ≥ 0 (default)       : x = [0.1667, 2.1667, 0.0], s =  0.0000, rho = 0.5774
                        A_ub * x = 2.3333, A_eq * x = [0.1667, 2.1667]
x2 ≤ 2, x3 = 0.25     : x = [0.25, 2.0, 0.25], s =  0.0000, rho = 0.8660
                        A_ub * x = 2.5000, A_eq * x = [0.0, 2.0]
x ≥ 0, free slack     : x = [0.5, 2.5, 0.0], s = -1.0000, rho = 0.0000
                        A_ub * x = 3.0000, A_eq * x = [0.5, 2.5]
x unbounded, s ≥ 0    : x = [-0.0, 2.5, -0.5], s =  0.0000, rho = 0.0000
                        A_ub * x = 2.0000, A_eq * x = [0.5, 2.5]
```

With x ≥ 0, the three rows cannot all be met (ρ > 0); the bounds are always met exactly, and x2 ≤ 2 with the fixed x3 = 0.25 (lo = hi) increase ρ. With `slack_sign = false`, the inequality slack is free (s < 0), so the row imposes no restriction and the equalities are met exactly; with `non_negative = false`, the constraints are feasible with x3 < 0 (−0.0 is a rounded zero).

### 4. Step 2 and α

```julia
using LPPinv, LinearAlgebra, Printf

# Step 2: α selects among the equally well-fitting solutions (x ≥ 0, inconsistent rows)
# x = vec(Xᵀ) (row by row), X ∈ ℝ^{3×3}: row sums [1, 10, 10] and column sums [1, 10, 11]
# (21 vs 22), trace(X) ≤ 5

A_eq   = Float64.([kron(I(3), ones(1, 3));                   # row sums
                   kron(ones(1, 3), I(3))])                  # column sums
b_eq   = [1.0, 10.0, 10.0, 1.0, 10.0, 11.0]
A_ub   = reshape(Float64.(vec(I(3))), 1, 9)                  # trace
b_ub   = [5.0]
models = [lppinv(A_ub = A_ub, b_ub = b_ub, A_eq = A_eq, b_eq = b_eq, alpha = a)
          for a in (0.0, 0.5, 1.0)]                          # Lasso, Elastic Net, Ridge
for (a, model) in zip((0.0, 0.5, 1.0), models)
    @printf("alpha = %.1f: rho = %.4f, residual = %.4f, solver = %s, final = %s\n",
            a, model.rho, model.residual, model.status["solver"], model.status["final"])
    display(round.(permutedims(reshape(vec(model.x), 3, 3)); digits = 4))
end
println("trace slack s = ", round(models[end].y[1]; digits = 4))
try
    lppinv(A_ub = A_ub, b_ub = b_ub, A_eq = A_eq, b_eq = b_eq, alpha = [0.0, 1.0])
catch e
    println(sprint(showerror, e))
end
```

Output:

```text
alpha = 0.0: rho = 0.4082, residual = 0.4082, solver = CLARABEL, final = optimal
3×3 Matrix{Float64}:
 0.0     0.5393  0.6274
 0.4121  2.2743  7.4803
 0.4213  7.0197  2.7257
alpha = 0.5: rho = 0.4082, residual = 0.4082, solver = CLARABEL, final = optimal
3×3 Matrix{Float64}:
 0.0     0.4167  0.75
 0.4167  2.3333  7.4167
 0.4167  7.0833  2.6667
alpha = 1.0: rho = 0.4082, residual = 0.4082, solver = OSQP, final = optimal
3×3 Matrix{Float64}:
 0.0     0.4167  0.75
 0.4167  2.3333  7.4167
 0.4167  7.0833  2.6667
trace slack s = 0.0
LPPinvError: alpha must be a single value in [0, 1]; selection by NRMSE was removed in 5.0.0.
```

The row and column sums are inconsistent, so the smallest achievable residual under x ≥ 0 and trace(X) ≤ 5 is ρ = 0.4082, attained for every α. α only selects among these solutions by their L1 and/or L2 distance to the anchor `zhat0`; for α = 0 (Lasso), several minimizers may exist. α must be a single value in [0, 1].

### 5. Reading the Results

```julia
using LPPinv, CLSP, LinearAlgebra, Printf, Random

# Reading the results: status, Step 1 vs Step 2, summary, and a bootstrap t-test

seed   = 123456789
rng    = Xoshiro(seed)
A_ub   = abs.(randn(rng, 10, 40))                            # A_ub * x ≥ 0 for x ≥ 0
b_ub   = 1.0 .+ rand(rng, 10)                                # U(1, 2)
A_eq   = randn(rng, 5, 40)
b_eq   = A_eq * rand(rng, 40)                                # consistent with x ≥ 0
b_ub[1] = -1.0                                               # infeasible first row
model  = lppinv(A_ub = A_ub, b_ub = b_ub, A_eq = A_eq, b_eq = b_eq)

# results
for key in ("step1", "rho", "final", "solver", "retry", "polish", "tol_v", "kkt_error",
            "scale", "bound_error", "eq_error")
    println(rpad(key, 12), ": ", get(model.status, key, "-"))
end
@printf("rho = %.6f  residual = %.6f\n", model.rho, model.residual)
@printf("||zhat|| (Step 1) = %.6f  ||z|| (Step 2) = %.6f\n", norm(model.zhat), norm(model.z))
@printf("violation of the first row: %.6f\n", dot(A_ub[1, :], vec(model.x)) - b_ub[1])

display(summary(model))

println("  Bootstrap t-test:")
res    = ttest(model; sample_size = 30, seed = seed)
for key in (:p_one_left, :p_one_right, :p_two_sided)
    @printf("    %s: %.6f\n", key, res[key])
end
```

Output:

```text
step1       : converged
rho         : bvls
final       : optimal
solver      : OSQP
retry       : nothing
polish      : true
tol_v       : 0.00012742931394159635
kkt_error   : 2.3673173312685405e-14
scale       : false
bound_error : 0.0
eq_error    : 4.864837682477877e-15
rho = 2.472339  residual = 2.472339
||zhat|| (Step 1) = 1.941540  ||z|| (Step 2) = 1.941540
violation of the first row: 1.924602
Estimator Configuration:
  Generalized inverse:   Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               true
  Regularization (α):           1.0000
  Bounds (x):                 [0, inf]
  Slack sign (S ≥ 0):             true
  Column scaling:                false
  Fixed variables:                  40

Numerical Stability:
  kappaC:                      10.4082
  kappaB:                       1.0000
  kappaA:                      10.4082
  rank:                             15

Goodness of Fit:
  r2_partial:                      NaN
  nrmse:                        0.4405
  nrmse_partial:                   NaN
  z_lower:        min=   -2.7779  max= 0.000e+00  mean=   -0.2668  sd=    0.6871
  z_upper:        min= 0.000e+00  max=    4.8657  mean=    0.4673  sd=    1.2036
  x_lower:        min=   -2.7779  max= 0.000e+00  mean=   -0.1601  sd=    0.5846
  x_upper:        min= 0.000e+00  max=    4.8657  mean=    0.2805  sd=    1.0239
  y_lower:        min=   -2.5518  max= 0.000e+00  mean=   -0.6935  sd=    0.9149
  y_upper:        min= 0.000e+00  max=    4.4697  mean=    1.2147  sd=    1.6025

  Bootstrap t-test:
    p_one_left: 0.922163
    p_one_right: 0.077837
    p_two_sided: 0.155674
```

The first inequality row cannot be met for x ≥ 0 (`A_ub` ≥ 0 elementwise and b_ub[1] = −1), so ρ > 0 and the estimate violates it. `status` reports a converged bounded Step 1 and a verified Step 2; ‖zhat‖ = ‖z‖, since the Step 1 estimate already is the minimum-norm point of the solution set. `summary` and `ttest` are those of CLSP.jl.

## User Reference

For comprehensive information on the estimator's capabilities, advanced configuration options, and implementation details, please refer to the [CLSP.jl package](https://github.com/econcz/CLSP.jl "Convex Least Squares Programming"), on which LPPinv is based, and to `?lppinv`.

To ensure cross-platform reproducibility, all CLSP implementations use a modified condition number function based on singular values, with a relative cutoff equal to `cond_tolerance * the largest singular value`.

```julia
model = lppinv(; c = nothing, A_ub = nothing, b_ub = nothing, A_eq = nothing, b_eq = nothing,
               non_negative = true, bounds = nothing, replace_value = NaN,
               tolerance = sqrt(eps(Float64)), cond_tolerance = nothing, slack_sign = true,
               kwargs...)
```

**LPPinv Keywords:**

`c` : *AbstractVector* of length *p*, optional<br>
Objective function coefficients. Accepted for API parity with pylppinv (and `scipy.optimize.linprog`); not used by CLSP (the objective is not optimized).

`A_ub` : *AbstractMatrix* of size *i* × *p*, optional<br>
Matrix for inequality constraints `A_ub`·x ≤ `b_ub`. Each row receives a slack variable s_i (S_ii = +1). A vector is read as a single row.

`b_ub` : *AbstractVector* of length *i*, optional<br>
Right-hand side vector for inequality constraints. Rows with `Inf` impose no restriction and are dropped; `-Inf` raises an `LPPinvError` (no x satisfies `A_ub`[i, :]·x ≤ −Inf); `NaN` raises a `CLSPError`.

`A_eq` : *AbstractMatrix* of size *j* × *p*, optional<br>
Matrix for equality constraints `A_eq`·x = `b_eq`. A vector is read as a single row.

`b_eq` : *AbstractVector* of length *j*, optional<br>
Right-hand side vector for equality constraints. ±`Inf` raises an `LPPinvError`; `NaN` raises a `CLSPError`.

`non_negative` : *Bool*, default = `true`<br>
If `true`, a missing lower bound is replaced by 0, and negative bounds raise an `LPPinvError`. If `false`, no default nonnegativity is applied.

`bounds` : `nothing`, `(low, high)`, a vector of pairs, or a *p* × 2 *matrix*, optional<br>
Bounds on variables, passed to `CLSP.clsp` as `bounds` and enforced exactly in both steps (bounded-variable least squares in Step 1, constraints in Step 2). A single pair `(low, high)` is applied to all variables; a vector of pairs or a matrix gives one pair per variable (or a single pair). `nothing` denotes a missing side (a missing lower bound becomes 0 if `non_negative = true`, a missing upper bound is unbounded) and ±`Inf` an unbounded side; a `-Inf` lower bound (or any negative bound) requires `non_negative = false`; low = high fixes a variable; low ≤ high is required (a `NaN` bound is passed to CLSP.jl, which throws a `CLSPError`). If `nothing`, defaults to `(0, nothing)` for each variable (non-negativity) or, with `non_negative = false`, to no bounds.

`replace_value` : *Real*, `NaN` or `nothing`, default = `NaN`<br>
Final replacement value for any component of the returned x that violates the specified bounds by more than the given tolerance. Since the bounds are enforced exactly by CLSP, this is only a safeguard (`model.status["bound_error"]` reports the largest bound violation, 0 in practice). If `nothing`, no component is replaced.

`tolerance` : *Real*, default = `sqrt(eps(Float64))`<br>
Tolerance of CLSP (passed as `tolerance`: the bound and KKT tolerances of the bounded first step and the bound tolerance of the second-step verification, tol_v = sqrt(`tolerance`) · s_u, where s_u = ‖zhat‖_∞ (else ‖zhat0‖_∞) is the scale of the unknowns) and of the bounds in `replace_value`.

`cond_tolerance` : *Real* or `nothing`, default = `nothing`<br>
Singular-value cutoff for the custom condition number function. If `nothing`, the implementation uses an internal relative cutoff of `1e-14`.

`slack_sign` : *Bool*, default = `true`<br>
If `true`, the slacks of the inequality rows must be ≥ 0 (CLSP.jl's `slack_sign`), so that each row `A_ub`[i, :]·x ≤ `b_ub`[i] is free on its feasible side and a least-squares row on its infeasible side. If `false`, the slacks are free and the inequality rows impose no restriction (Example 3).

Please note that either `A_ub` and `b_ub` or `A_eq` and `b_eq` must be provided.

**CLSP Keywords** (passed via `kwargs...` to `CLSP.clsp`; see the [CLSP.jl README](https://github.com/econcz/CLSP.jl)):<br>
`r` : *Integer*, default = `1`<br>
Number of refinement iterations. Since LPPinv has no model rows (`M`), the refinement has no effect (`model.r` = 1).

`Z` : *AbstractMatrix* or `nothing`, default = `nothing`<br>
A symmetric idempotent matrix (projector) on z = (x, s) for the Bott–Duffin inverse, of size (p + i) × (p + i) (after dropping the rows with `b_ub` = `Inf`). With bounds or signed slacks, `Z` must be diagonal (0/1), and the coordinates excluded by `Z` must admit 0.

`rcond` : *Real* or *Bool*, default = `false`<br>
Relative cutoff on the singular values of `A`·`Z`, which defines `A`_k (used in both steps). `false`: sqrt(max(size(`A`))·eps); `true`: `tolerance`; a number: the given cutoff. A discarded singular value is treated as an exact zero.

`iteration_limit` : *Integer*, default = `50`<br>
Maximum number of passes of the bounded first step, after which the Clarabel fallback is used.

`final` : *Bool*, default = `true`<br>
If `true`, the second step is solved: z minimizes a weighted L1/L2 norm around the unbounded first-step estimate `zhat0` subject to `A`_k`z` = w* and to the bounds and slack signs, where w* = `A`_k`zhat` is the fitted vector of the bounded least-squares problem of the first step. If `false`, `z` = `zhat`.

`alpha` : *Real* or `nothing`, default = `nothing`<br>
    Regularization parameter (weight) in the final convex program, a single value in [0, 1]:<br>
    - `α = 0`: Lasso (L1 norm)<br>
    - `α = 1`: Tikhonov Regularization/Ridge (L2 norm)<br>
    - `0 < α < 1`: Elastic Net, whose effect depends on the units of x (see the limitations of CLSP.jl)<br>
    If `nothing`, α = 1: the solution is then unique and, for `Z` = I, the minimum-norm point (x, s) among the bounded least-squares solutions. A vector or tuple throws an `LPPinvError` (the selection by NRMSE was removed in pylppinv 5.0.0, since all α attain the same residual); `NaN`, `Inf`, non-numeric and out-of-range values throw a `CLSPError`.

`scale` : *Bool*, default = `false`<br>
If `true`, the columns of `A`·`Z` are equilibrated in both steps (the minimum-norm selection is then made in the scaled variables). Requires a diagonal (0/1) `Z`.

`solver`, `solver_options...` : optional<br>
Solver of the second step (*"OSQP"* or *"CLARABEL"*; default: Clarabel for α < 1, OSQP for α = 1 with a Clarabel retry) and its attributes, e.g. `solver = "CLARABEL"` or `eps_abs = 1e-12`.

The keywords `problem`, `C`, `S`, `M` and `b` are set by LPPinv, which builds the canonical form itself.

**Returns:**
The fitted CLSP model (*CLSPModel*; see the CLSP.jl README for all fields and methods). Selected fields:

`model.x` : *AbstractVector*<br>
the *p* variables x.

`model.y` : *AbstractVector*<br>
the slacks s of the inequality rows (s = `b_ub` − `A_ub`·x up to the misfit of the rows; empty without `A_ub`).

`model.z`, `model.zhat`, `model.zhat0` : *AbstractVector*<br>
final solution z = (x, s), first-step (bounded least-squares) estimate, and unbounded first-step estimate `A`_k⁺`b` (the anchor of the second step).

`model.A`, `model.b` : *AbstractMatrix*, *AbstractVector*<br>
canonical matrix [`A_ub` | I; `A_eq` | 0] and right-hand side [`b_ub`; `b_eq`] (without the dropped rows).

`model.x_lb`, `model.x_ub`, `model.bounds`, `model.slack_sign`<br>
bounds on x as applied (−`Inf`/`Inf` if unbounded), as passed to CLSP (one pair per variable), and the sign restriction of the slacks.

`model.rho`, `model.residual`<br>
smallest residual norm ‖`b` − w*‖₂ under the bounds (0 if the constraints are feasible within the numerical rank of `A`, i.e. on the system retained by the cutoff `rcond`; the original constraints can be feasible with ρ > 0, see Limitations; `nothing` if `final` is `false`) and residual norm ‖`b` − `A``z`‖₂ of the returned z.

`model.status` : *Dict*<br>
statuses of the last solve: `step1`, `rho`, `final`, `solver`, `retry`, `polish`, `tol_v`, `kkt_error`, `scale`, `bound_error`, `eq_error` (Example 5).

`model.fixed`, `model.fixed_at`, `model.rank`, `model.sv_discarded`<br>
components of z in the final working set of the first step (fixed at a bound; a free component can also end at a bound: with `A_eq` = I₂, `b_eq` = (2, 1) and bounds (0, 2), x = (2, 1) with no component fixed) and the pass of fixing, effective rank of `A`·`Z`, and discarded singular values.

`model.kappaC`, `model.kappaB`, `model.kappaA`<br>
spectral κ() for the constraint rows, for *B* = `A`*C_canon*⁺ and for `A` (without model rows, `A` consists of the constraint rows only).

`model.nrmse`, `model.z_lower`, `model.z_upper`, `model.x_lower`, `model.x_upper`, `model.y_lower`, `model.y_upper`<br>
NRMSE of the constraint rows and heuristic condition-weighted sensitivity bands (`nrmse_partial` and `r2_partial` are `NaN` without model rows).

`summary()`, `corr()` (row-deletion diagnostics of the constraint rows) and `ttest()` of CLSP.jl apply to the model. `cv_alpha()` is not informative for LPPinv, since it holds out model rows, which LPPinv does not have; it returns α = 1 with a warning.

**Errors:**<br>
An `LPPinvError` (fields `message` and `code`; the counterpart of `LPPinvInputError` in pylppinv and `lppinvError` in rlppinv) is thrown if no complete constraint set (`A_ub`, `b_ub`) or (`A_eq`, `b_eq`) is given; if a matrix and its right-hand side have different numbers of rows, or `A_ub` and `A_eq` different numbers of columns; if the number of bounds is neither 1 nor the number of variables, or a bound is not a (low, high) pair; for negative bounds with `non_negative = true`; for `b_ub` = `-Inf` or an infinite `b_eq`; if no row with a finite right-hand side remains; for a vector or tuple of α; and for complex or non-numeric data. Errors detected by CLSP.jl (e.g. low > high or `NaN` in `b_ub`) are thrown as `CLSPError`.

```julia
try
    lppinv(A_ub = [1 0; 0 1], b_ub = [1, -Inf])
catch e
    e isa LPPinvError ? e.message : rethrow()
end
# "b_ub must not contain -Inf (no x satisfies A_ub @ x <= -Inf)."
```

| Message | Cause |
|---|---|
| At least one complete constraint set (A_ub, b_ub) or (A_eq, b_eq) must be provided. | Neither pair is given, or a matrix without its right-hand side (or vice versa). |
| A_ub and b_ub must have the same number of rows: …. / A_eq and b_eq must have the same number of rows: …. | Non-conformable right-hand side. |
| A_ub and A_eq must have the same number of columns: …. | Different numbers of variables. |
| b_ub must not contain -Inf (no x satisfies A_ub @ x <= -Inf). / b_eq must not contain inf or -inf. | An impossible constraint; it is not dropped, since that would hide the infeasibility (the messages of pylppinv). |
| At least one constraint with a finite right-hand side must be provided. | All rows have `b_ub` = `Inf`. |
| Bounds length … does not match number of variables …. / Each bounds element must be a (low, high) pair. | Malformed `bounds`. |
| Negative lower or upper bounds are not allowed in linear programs. | A negative bound (including `-Inf`) with `non_negative = true`; use `non_negative = false`. |
| alpha must be a single value in [0, 1]; selection by NRMSE was removed in 5.0.0. | A vector or tuple of α (the version refers to pylppinv 5.0.0). |
| … must be true or false. / replace_value must be nothing, NaN or a number. | Invalid `non_negative`, `slack_sign` or `replace_value`. |
| A_eq must be real, not complex. / A_eq must be a numeric matrix. / b_eq must be a numeric vector. (likewise `A_ub`, `b_ub`) | Complex or non-numeric data. |

## Warnings and Troubleshooting

LPPinv.jl issues no warnings of its own: the warnings of a fit come from CLSP.jl, i.e. from a bounded first step that did not converge (the Clarabel fallback is then used, `status["step1"]` = *"bvls fallback"*, or the last feasible point is kept) or from a second step that fell back to `zhat` (`status["final"]` = *"fallback: \<reason\>"*). See the section *Warnings and Troubleshooting* of the [CLSP.jl README](https://github.com/econcz/CLSP.jl "Convex Least Squares Programming") for their meaning and remedies (e.g. `scale = true` for columns of very different magnitude, another `solver`, a larger `iteration_limit` or `rcond`). The reliable way to check a fit programmatically is `model.status` (Example 5); `with_logger(NullLogger()) do … end` silences the warnings.

## Limitations

- **The objective is not optimized.** `c` is accepted for API parity with pylppinv but is not used: for constraints feasible within the numerical rank of `A`, LPPinv returns the minimum-norm feasible point (α = 1) or the feasible point closest to the anchor `zhat0` in the L1/L2 sense (α < 1), not an optimal vertex of the LP (Example 1). For the LP optimum, use an LP solver.
- **Soft constraint rows.** The inequality and equality rows are least-squares rows: for infeasible constraints, they are traded off against each other and are not met exactly (Example 2); a hard-constraint mode is not implemented in CLSP.jl. Only the bounds on x and the signs of the slacks are enforced exactly. A large row weight approximates a hard row at the cost of a larger κ(`A`).
- **Numerical rank.** A direction of `A` discarded by the cutoff `rcond` is treated as an exact zero, so that a feasible but ill-conditioned system can be returned with ρ > 0: with `A_eq` = diag(1, 10⁻⁹) and `b_eq` = (1, 2), the default fit is x = (1, 0) with ρ = 2 and the status *'optimal'*, although x = (1, 2·10⁹) is feasible (here, `rcond = 0` or `scale = true` recovers it, with other implications for other data). Check the residuals of the original rows: of the equalities, and the positive parts of the violations of the inequalities.
- **The norm includes the slacks.** The minimum-norm selection of Step 2 (α = 1) minimizes ‖x‖² + ‖s‖², not ‖x‖² alone, so the result depends on how the inequality rows are scaled (with `scale = true`, it is made in the scaled variables).
- **Numerical range.** All steps use `A`_k, so a singular value below the cutoff `rcond` is treated as an exact zero, and ρ is the smallest residual only within the numerical range of `A`.
- **Accuracy of Step 2.** The second step is verified to the tolerance tol_v = sqrt(`tolerance`) · s_u (feasibility, not optimality); values near an active bound may differ from the exact minimizer of Step 2 by a small multiple of the solver tolerance.
- **No model rows.** LPPinv has no model rows, so `r` > 1, `nrmse_partial`, `r2_partial`, `ttest(model; partial = true)` and `cv_alpha()` have no effect or are not informative.
- **Dense linear algebra.** All matrices are dense, every solve computes an SVD of the (i + j) × (p + i) canonical matrix and builds a JuMP model for Step 2, so time and memory grow quickly with the number of variables (see the CLSP.jl README).

## Julia-Specific Differences

LPPinv.jl 1.0.0 is a port of rlppinv 3.0.0 and, like rlppinv, follows pylppinv 5.0.0 in its canonical form, defaults, results, statuses and errors. The differences are those of [CLSP.jl](https://github.com/econcz/CLSP.jl#julia-specific-differences) (the solvers of Step 2 through JuMP, `Random.Xoshiro`, 1-based indices) and the following:

- **Inputs.** `nothing` and `NaN` replace *None* and *nan*; `bounds` are given as `(lo, hi)`, a vector of pairs or a *p* × 2 matrix with `nothing` for an unbounded side (a `NaN` bound is passed to CLSP.jl, which throws a `CLSPError`); matrices may also be given as vectors (one row).
- **Errors.** Errors are thrown as `LPPinvError` (pylppinv: `LPPinvInputError`, rlppinv: `lppinvError`) or `CLSPError`, with the messages of pylppinv.

`test/runtests.jl` (27 tests, `Pkg.test("LPPinv")`) checks feasible, infeasible and equality-only programs, bounds, α and the errors against pylppinv 5.0.0. On 40 random LP-type problems (inequality and equality rows, bounds, free variables, α ∈ {0, 0.5, 1}), LPPinv.jl and pylppinv 5.0.0 gave the same statuses and solvers and z within 1.4·10⁻⁷.

```julia
using Pkg; Pkg.test("LPPinv")
```

## What's New in 1.0.0

Version 1.0.0 is the first release: a Julia port of rlppinv 3.0.0 (the methodology of pylppinv 5.0.0) on CLSP.jl 1.0.0; the full list is in [CHANGELOG.md](CHANGELOG.md).

- `lppinv()`: linear programs (`A_ub`·x ≤ `b_ub`, `A_eq`·x = `b_eq`, x ≥ 0 or other bounds) in the canonical form of CLSP with signed inequality slacks, rows with `b_ub` = `Inf` dropped, and `replace_value`; the bounds and the slack signs are enforced exactly in both steps.
- `LPPinvError` with the messages of pylppinv.
- Test suite `test/runtests.jl` (27 tests; references of pylppinv 5.0.0), run by `Pkg.test`.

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

## Acknowledgements

The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

## Bibliography
Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

## License
MIT License — see the [LICENSE](LICENSE) file.
