# [Examples](@id examples)

## [1. LPPinv vs. an LP Solver](@id 1-lppinv-vs-an-lp-solver)

```julia
using LPPinv, JuMP, HiGHS, Printf

# LP: maximize x1 + 2 x2 subject to x1 + x2 ≤ 4, x1 - x2 ≤ 1, x1 + 3 x2 ≤ 9,
# x ≥ 0

c      = [-1.0, -2.0]                             # an LP solver minimizes c'x
A_ub   = [1.0  1.0;
          1.0 -1.0;
          1.0  3.0]
b_ub   = [4.0, 1.0, 9.0]
lp     = Model(HiGHS.Optimizer); set_silent(lp)   # the LP optimum (a vertex)
@variable(lp, x[1:2] >= 0)
@constraint(lp, A_ub * x .<= b_ub)
@objective(lp, Min, c' * x)
optimize!(lp)
x_lp   = value.(x)
model  = lppinv(c = c, A_ub = A_ub, b_ub = b_ub)  # c is accepted, but not used

# results
x_hat  = vec(model.x)
println("LP:     x = ", round.(x_lp; digits = 4), "  c'x = ",
        round(c' * x_lp; digits = 4))
println("lppinv: x = ", round.(x_hat; digits = 4), "  c'x = ",
        round(c' * x_hat; digits = 4))
println("slacks s = b_ub - A_ub * x: ", round.(model.y; digits = 4))
@printf("rho = %.1e  status: %s\n", model.rho, model.status["final"])
```

Output:

```text
LP:     x = [1.5, 2.5]  c'x = -6.5
lppinv: x = [2.0, 2.0]  c'x = -6.0
slacks s = b_ub - A_ub * x: [0.0, 1.0, 1.0]
rho = 2.2e-16  status: optimal
```

The LP solver (HiGHS via JuMP; both are installed with CLSPModels.jl, but must be added to the environment to be loaded) returns the optimum of the LP, the vertex (1.5, 2.5). LPPinv ignores `c` and returns the feasible point with the smallest ‖x‖² + ‖s‖², x = (2, 2): it lies on the first constraint (s₁ = 0) but is not a vertex, so it is a feasible, but not an optimal, solution of the LP.

- **ρ and status.** Look first at ρ (`model.rho`) and `model.status`: ρ ≈ 0 means that the constraints are met (within the numerical rank of `A`, see [The Estimator](@ref the-estimator)), and *"optimal"* means that Step 2 was solved and verified.
- **Slacks.** The slacks of the inequality rows are returned in `model.y`.

LPPinv is therefore no substitute for an LP solver when the objective matters; it is useful when a regularized point of an underdetermined, ill-posed or infeasible linear system is sought (see [LPPinv versus an LP Solver](@ref lppinv-versus-an-lp-solver)).

## [2. Infeasible Constraints: Soft Rows](@id 2-infeasible-constraints-soft-rows)

```julia
using LPPinv, Printf

# Infeasible constraints: x1 + x2 ≤ 1 and x1 + x2 = 3, x ≥ 0

A_ub   = [1.0 1.0]
b_ub   = [1.0]
A_eq   = [1.0 1.0]
b_eq   = [3.0]
for weight in (1.0, 1.0e3)  # weight of the equality row
    model = lppinv(A_ub = A_ub, b_ub = b_ub, A_eq = weight * A_eq,
                   b_eq = weight * b_eq)
    x     = vec(model.x)
    @printf("weight = %g: x = %s, x1 + x2 = %.4f, s = %.4f\n",
            weight, round.(x; digits = 4), sum(x), model.y[1])
    @printf("  rho = %.4f, residual = %.4f, step1 = %s, final = %s, \
             kappaA = %.1f\n",
            model.rho, model.residual, model.status["step1"],
            model.status["final"], model.kappaA)
end
```

Output:

```text
weight = 1: x = [1.0, 1.0], x1 + x2 = 2.0000, s = 0.0000
  rho = 1.4142, residual = 1.4142, step1 = converged, final = optimal, kappaA = 3.2
weight = 1000: x = [1.5, 1.5], x1 + x2 = 3.0000, s = 0.0000
  rho = 2.0000, residual = 2.0000, step1 = converged, final = optimal, kappaA = 1414.2
```

No x satisfies both rows. With equal weights, both rows are least-squares rows on their violated sides (s = 0), and the estimate is the compromise x1 + x2 = 2 with ρ = √2, which meets neither row.

Neither row is a hard constraint: scaling a row (and its right-hand side) by a large weight makes it nearly binding (here, the equality), at the cost of a larger κ(`A`); this is a penalty approach, and ρ then refers to the weighted system.

## [3. Bounds and Slack Signs](@id 3-bounds-and-slack-signs)

```julia
using LPPinv, Printf

# Bounds and slack signs: x1 + x2 + x3 ≤ 2, x1 - x3 = 0.5, x2 = 2.5
# (infeasible for x ≥ 0)

A_ub   = [1.0 1.0 1.0]
b_ub   = [2.0]
A_eq   = [1.0 0.0 -1.0;
          0.0 1.0  0.0]
b_eq   = [0.5, 2.5]
for (label, kw) in [("x ≥ 0 (default)       ", (;)),
                    ("x2 ≤ 2, x3 = 0.25     ", (bounds = [(0, nothing), (0, 2),
                                                          (0.25, 0.25)],)),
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

With x ≥ 0, the three rows cannot all be met (x2 = 2.5 and x1 ≥ 0.5 exceed the sum of 2), and the misfit is shared by the rows (ρ > 0). The bounds are always met exactly: an upper bound x2 ≤ 2 and a fixed value x3 = 0.25 (lo = hi) restrict the solution further and increase ρ.

With `slack_sign = false`, the slack of the inequality row is free (s < 0), so the row imposes no restriction and the equalities are met exactly. Without the default non-negativity (`non_negative = false`), the constraints are feasible with x3 < 0 (the printed −0.0 is a rounded zero).

## [4. Step 2 and α](@id 4-step-2-and-α)

```julia
using LPPinv, LinearAlgebra, Printf

# Step 2: α selects among the equally well-fitting solutions (x ≥ 0,
# inconsistent rows); x = vec(Xᵀ) (row by row), X ∈ ℝ^{3×3}: row sums
# [1, 10, 10] and column sums [1, 10, 11] (21 vs 22), trace(X) ≤ 5

A_eq   = Float64.([kron(I(3), ones(1, 3));   # row sums
                   kron(ones(1, 3), I(3))])  # column sums
b_eq   = [1.0, 10.0, 10.0, 1.0, 10.0, 11.0]
A_ub   = reshape(Float64.(vec(I(3))), 1, 9)  # trace
b_ub   = [5.0]
models = [lppinv(A_ub = A_ub, b_ub = b_ub, A_eq = A_eq, b_eq = b_eq, alpha = a)
          for a in (0.0, 0.5, 1.0)]          # Lasso, Elastic Net, Ridge
for (a, model) in zip((0.0, 0.5, 1.0), models)
    @printf("alpha = %.1f: rho = %.4f, residual = %.4f, solver = %s, \
             final = %s\n",
            a, model.rho, model.residual, model.status["solver"],
            model.status["final"])
    display(round.(permutedims(reshape(vec(model.x), 3, 3)); digits = 4))
end
println("trace slack s = ", round(models[end].y[1]; digits = 4))
try
    lppinv(A_ub = A_ub, b_ub = b_ub, A_eq = A_eq, b_eq = b_eq,
           alpha = [0.0, 1.0])
catch e
    println(sprint(showerror, e))
end
```

Output:

```text
alpha = 0.0: rho = 0.4082, residual = 0.4082, solver = CLARABEL, final = optimal
3×3 Matrix{Float64}:
 0.0     0.492   0.6747
 0.4142  2.2969  7.4556
 0.4191  7.0444  2.7031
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

The row and column sums are inconsistent, so the smallest achievable residual under x ≥ 0 and trace(X) ≤ 5 is ρ = 0.4082, attained for every α (`residual` = `rho`).

α only selects among these solutions by their L1 and/or L2 distance to the unbounded anchor `zhat0`. For α = 0, this problem has many minimizers with the same L1 distance (15.3889, which the Elastic Net and Ridge solutions also attain), and the solver returns one of them: the printed Lasso table is one possible solution and can differ between versions, solvers and platforms, while ρ and the L1 distance do not (LPPinv.jl 1.0.0 returns the Lasso table of the rlppinv 3.1.0 and pylppinv 5.1.0 READMEs, within 10⁻⁷).

α must be a single value in [0, 1]: vectors of candidates, which were evaluated by NRMSE in earlier versions of rlppinv and pylppinv, throw an `LPPinvError` (the message refers to version 5.0.0 of the Python packages, which corresponds to rlppinv 3.0.0).

## [5. Reading the Results](@id 5-reading-the-results)

```julia
using LPPinv, CLSPModels, LinearAlgebra, Printf, Random

# Reading the results: status, Step 1 vs Step 2, summary and a bootstrap t-test

seed   = 123456789
rng    = Xoshiro(seed)
A_ub   = abs.(randn(rng, 10, 40))        # A_ub * x ≥ 0 for x ≥ 0
b_ub   = 1.0 .+ rand(rng, 10)            # U(1, 2)
A_eq   = randn(rng, 5, 40)
b_eq   = A_eq * rand(rng, 40)            # consistent with x ≥ 0
b_ub[1] = -1.0                           # infeasible first row
model  = lppinv(A_ub = A_ub, b_ub = b_ub, A_eq = A_eq, b_eq = b_eq)

# results
for key in ("step1", "rho", "final", "solver", "retry", "polish", "tol_v",
            "kkt_error", "scale", "bound_error", "eq_error")
    println(rpad(key, 12), ": ", get(model.status, key, "-"))
end
@printf("rho = %.6f  residual = %.6f\n", model.rho, model.residual)
@printf("||zhat|| (Step 1) = %.6f  ||z|| (Step 2) = %.6f\n", norm(model.zhat),
        norm(model.z))
@printf("violation of the first row: %.6f\n",
        dot(A_ub[1, :], vec(model.x)) - b_ub[1])

display(summary(model))

println("  Bootstrap t-test:")
res    = ttest(model; sample_size = 30, seed = seed)
for (key, val) in pairs(res)
    @printf("    %s: %.6f\n", key, val)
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
kkt_error   : 7.475738940848023e-15
scale       : false
bound_error : 0.0
eq_error    : 1.1118048329434163e-15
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
    nrmse: 0.440510
    mean_null: 0.415360
    std_null: 0.094498
    failures: 0.000000
```

`status` reports the outcome of the bounded first step (`step1`), the source of w* (`rho`), the outcome and solver of the second step (`final`, `solver`, `retry`, `polish`), the bound tolerance of the verification (`tol_v`; every equality row is also checked in its own terms, see the CLSPModels.jl README), the achieved errors (`kkt_error`, `bound_error`, `eq_error`) and `scale`; it is the reliable way to check a fit programmatically. Here Step 1 converged, Step 2 was solved and verified and the bounds hold exactly (`bound_error` = 0); the equal norms show that Step 2 leaves the Step 1 estimate unchanged here.

Since `A_ub`·x ≥ 0 for x ≥ 0, the first row (≤ −1) cannot be met; it is violated in least squares, while the other rows are traded off against it, and ρ > 0. *Fixed variables* in the summary counts the components of z = (x, s) in the final working set of Step 1. The bootstrap t-test compares the observed NRMSE with the mean of NRMSE values from resampled residuals; see the CLSPModels.jl README for its interpretation.
