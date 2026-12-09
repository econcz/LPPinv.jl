# Troubleshooting and Limitations

## [Warnings and Troubleshooting](@id warnings-and-troubleshooting)

LPPinv issues no warnings of its own: the warnings of a fit come from CLSPModels.jl, i.e. from

- a bounded first step that did not converge (the Clarabel fallback is then used, `status["step1"]` = *"bvls fallback"*, or the last feasible point is kept),
- a second step that fell back to `zhat` (`status["final"]` = *"fallback: <reason>"*) or
- rows of a connected block of `A` that differ in scale by more than 10¹² (the supported range of CLSPModels.jl 1.0.0): the small rows are met only to the rounding of the large ones, also when the status is *"optimal"* (check them, e.g. `A_eq * vec(model.x) .- b_eq`, or measure the large and the small quantities in units closer to each other).

See the section *Warnings and Troubleshooting* of the [CLSPModels.jl README](https://econcz.github.io/CLSPModels.jl/stable/troubleshooting/#warnings-and-troubleshooting) for their meaning and remedies (e.g. `scale = true` for columns of very different magnitude, another `solver`, a larger `iteration_limit` or `rcond`). The reliable way to check a fit programmatically is `model.status` (Example 5); the warnings are `@warn` log records, which `with_logger(NullLogger()) do … end` (from `Logging`) silences and a custom logger can turn into errors.

## [Limitations](@id limitations)

- **The objective is not optimized.** `c` is accepted for API parity with pylppinv but is not used: for constraints feasible within the numerical rank of `A`, LPPinv returns the minimum-norm feasible point (α = 1) or the feasible point closest to the anchor `zhat0` in the L1/L2 sense (α < 1), not the optimum of the LP ([Example 1](@ref 1-lppinv-vs-an-lp-solver), [LPPinv versus an LP Solver](@ref lppinv-versus-an-lp-solver)). For the LP optimum, use an LP solver.
- **Soft constraint rows.** The inequality and equality rows are least-squares rows: for infeasible constraints, they are traded off against each other. Individual rows may still be met exactly ([Soft Rows and Hard Bounds](@ref soft-rows-and-hard-bounds)); with equal weights in Example 2, neither row is met. A hard-constraint mode is not implemented in CLSPModels.jl. Only the bounds on x and the signs of the slacks are enforced exactly. A large row weight approximates a hard row at the cost of a larger κ(`A`).
- **Numerical rank.** All steps use `A`\_k: a direction of `A` discarded by the cutoff `rcond` is treated as an exact zero, and ρ is the smallest residual only within the numerical range of `A`.
- **Feasible but ill-conditioned systems.** A feasible but ill-conditioned system can therefore be returned with ρ > 0: with `A_eq` = diag(1, 10⁻⁹) and `b_eq` = (1, 2), the default fit is x = (1, 0) with ρ = 2 and the status *'optimal'*, although x = (1, 2·10⁹) is feasible (here, `rcond = 0` or `scale = true` recovers it, with other implications for other data). Check the residuals of the original rows (`model.residual`): of the equalities, and the positive parts of the violations of the inequalities.
- **The norm includes the slacks.** The minimum-norm selection of Step 2 (α = 1) minimizes ‖x‖² + ‖s‖², not ‖x‖² alone, so the result depends on how the inequality rows are scaled (with `scale = true`, it is made in the scaled variables).
- **Accuracy of Step 2.** The second step is verified to the tolerance tol\_v = sqrt(`tolerance`) · s\_u (feasibility, not optimality); values near an active bound may differ from the exact minimizer of Step 2 by a small multiple of the solver tolerance. A polished solution (`status["polish"]` = `true`; with a diagonal `Z`, such as the default `Z` = I, for every α) is exact up to rounding within the supported range of row scales (see the CLSPModels.jl README).
- **No model rows.** LPPinv has no model rows, so `r` > 1, `nrmse_partial`, `r2_partial`, `ttest(model; partial = true)` and `cv_alpha()` have no effect or are not informative.
- **Dense linear algebra.** All matrices are dense, and every solve computes an SVD of the (i + j) × (p + i) canonical matrix and builds a JuMP model for Step 2, so time and memory grow quickly with the number of variables (see the CLSPModels.jl README).
