# [How LPPinv Works](@id how-lppinv-works)

## [The Canonical Form](@id the-canonical-form)

`lppinv()` accepts the constraints of a linear program: `A_ub`·x ≤ `b_ub`, `A_eq`·x = `b_eq` and `bounds` on x. Each inequality row receives a slack variable s ≥ 0, and the constraints are written as one linear system in the canonical form of CLSP:

```text
A z = b,      A = [ A_ub  I ]      z = [ x ]      b = [ b_ub ]
                  [ A_eq  0 ]          [ s ]          [ b_eq ]

lb ≤ x ≤ ub   (bounds, x ≥ 0 by default),      s ≥ 0   (slack_sign = true)
```

In the notation of CLSPModels.jl, LPPinv solves a general problem (`problem = "general"`, i.e. neither AP (TM) nor CMLS (RP)) with `C` = [`A_ub`; `A_eq`], `S` = [I; 0] (S\_ii = +1 encodes "≤"), no model rows (`M`), `bounds` on x and `slack_sign = true`. x is returned as `model.x` (a p × 1 matrix) and s as `model.y`.

- **Infinite right-hand sides.** Rows with `b_ub` = `Inf` impose no restriction and are dropped together with their slacks; `b_ub` = `-Inf` (no x satisfies the row) and an infinite `b_eq` throw an `LPPinvError`.
- **Native bounds.** The bounds and the signs of the slacks are passed to CLSPModels.jl and enforced exactly in both steps, as in rlppinv 3.0.0 and later and pylppinv 5.0.0 and later. Earlier versions of rlppinv and pylppinv appended the bounds as additional constraint rows and replaced out-of-bound values by `replace_value` afterwards.

## [Soft Rows and Hard Bounds](@id soft-rows-and-hard-bounds)

The rows of `A` are fitted *in least squares*, as in CLSPModels.jl. If the constraints are feasible within the numerical rank of `A`, they are met (up to the numerical tolerance); if they are infeasible, they are traded off against each other as soft least-squares rows. An individual row can still be met exactly: for the rows x₁ = 0, x₁ = 2 and x₂ = 3, the fit is (1, 3), which meets the third row; with equal weights in [Example 2](@ref 2-infeasible-constraints-soft-rows), neither row is met.

An inequality row is free on its feasible side (its slack s ≥ 0 absorbs the difference) and a least-squares row on its infeasible side (s = 0); an equality row is a least-squares row. Only the bounds on x and the signs of the slacks are exact (hard) restrictions, enforced in both steps; a hard-constraint mode is not implemented.

## [The Estimator](@id the-estimator)

LPPinv fits the canonical system with the two steps of CLSP; the [CLSPModels.jl README](https://econcz.github.io/CLSPModels.jl/stable/method/#how-clsp-works) documents the algorithm in detail.

```text
Step 1:  zhat ∈ argmin ‖b − A_k z‖₂   subject to   lb ≤ x ≤ ub,   s ≥ 0
Step 2:  z*   = argmin (1 − α)‖z − zhat0‖₁ + α‖z − zhat0‖₂²
                subject to   A_k z = w*,   lb ≤ x ≤ ub,   s ≥ 0
```

- **Step 1** computes the unbounded estimate zhat0 = `A`\_k⁺`b` (`model.zhat0`) from one SVD of `A`, where `A`\_k is `A` with the singular values below the cutoff `rcond` set to zero. It then solves the bounded least-squares problem by bounded-variable least squares (Lawson–Hanson, Stark–Parker), verified by the full KKT conditions, with a bounded least-squares fallback solved by Clarabel (`model.zhat`, `model.status["step1"]`).
- **Step 2** (if `final = true`, the default) keeps the fitted vector w* = `A`\_k·zhat fixed and selects, among the equally well-fitting solutions, the one closest to the anchor zhat0. All α attain the same residual ρ. It is solved through JuMP by OSQP (α = 1, with a Clarabel retry) or Clarabel (α < 1) and verified (`model.status["final"]`); if the solver fails, z = zhat is returned with a warning.
- **α.** For α = 1 (Ridge, the default) and the default `Z` = I, z* is the minimum-norm point (x, s), i.e. the point with the smallest ‖x‖² + ‖s‖² among all bounded least-squares solutions: for feasible constraints, the feasible point of minimum norm. For α = 0 (Lasso) and 0 < α < 1 (Elastic Net), z* minimizes the L1 or mixed distance to zhat0 ([Example 4](@ref 4-step-2-and-α)).
- **ρ.** ρ = ‖`b` − `A`\_k·zhat‖₂ (`model.rho`; `nothing` with `final = false`) measures the infeasibility of the constraint system *retained by the cutoff* `rcond`: ρ = 0 if the constraints are feasible within the numerical rank of `A`, and ρ > 0 otherwise. Feasibility of the original equations can be lost to this truncation (see *Numerical rank* in [Limitations](@ref limitations)).
- **`residual`.** `model.residual` = ‖`b` − `A`z‖₂ is the residual norm of the returned z on the original rows; it equals ρ (up to solver accuracy) unless singular values were discarded; a fallback to zhat has the same fitted vector w*.
- **Working set.** The components of z (x followed by s) in the final working set of Step 1, i.e. fixed at a bound by the active-set method, are reported in `model.fixed`. This is not the set of binding bounds: with `A_eq` = I₂, `b_eq` = (2, 1) and bounds (0, 2), the fit is x = (2, 1) with no component fixed, although x₁ is at its upper bound.

The cutoff, the tolerances, the solvers, the verification and the polish of both steps are documented in the CLSPModels.jl README: [Step 1](https://econcz.github.io/CLSPModels.jl/stable/method/#step-1-pseudoinverse-estimate), [Bounds and Signed Slacks](https://econcz.github.io/CLSPModels.jl/stable/method/#bounds-and-signed-slacks-bounded-variable-least-squares), [Step 2](https://econcz.github.io/CLSPModels.jl/stable/method/#step-2-convex-correction), [Solvers and Verification](https://econcz.github.io/CLSPModels.jl/stable/method/#solvers-and-verification), [Connected Blocks and Row Scales](https://econcz.github.io/CLSPModels.jl/stable/method/#connected-blocks-and-row-scales), [Diagnostics](https://econcz.github.io/CLSPModels.jl/stable/method/#diagnostics) and [Limitations](https://econcz.github.io/CLSPModels.jl/stable/troubleshooting/#limitations).

## [LPPinv versus an LP Solver](@id lppinv-versus-an-lp-solver)

An LP solver optimizes the objective `c` over the feasible set: an underdetermined LP can have a unique optimum, or none if the objective is unbounded on the feasible set, and the solver returns no solution if the constraints are infeasible.

LPPinv does not optimize `c` (it is accepted for API parity only): it fits the constraint rows by least squares and uses its norm criterion to select a solution, i.e. the minimum-norm point for α = 1 or the point closest to the anchor zhat0 in the L1/L2 sense for α < 1.

For constraints feasible within the numerical rank of `A`, the result is a feasible point, generally not an optimal one ([Example 1](@ref 1-lppinv-vs-an-lp-solver)); for infeasible constraints, it is the least-squares compromise between the rows ([Soft Rows and Hard Bounds](@ref soft-rows-and-hard-bounds)). LPPinv is therefore no substitute for an LP solver when the objective matters; it is useful when a regularized point of an underdetermined, ill-posed or infeasible linear system is sought.
