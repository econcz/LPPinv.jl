# [User Reference](@id user-reference)

For comprehensive information on the estimator's capabilities, advanced configuration options and implementation details, please refer to the [CLSPModels.jl package](https://github.com/econcz/CLSPModels.jl), on which LPPinv is based, and to `?lppinv`.

To ensure cross-platform reproducibility, all CLSP implementations use a modified condition number function based on singular values, with a relative cutoff equal to `cond_tolerance` times the largest singular value.

```julia
model = lppinv(; c = nothing, A_ub = nothing, b_ub = nothing, A_eq = nothing,
               b_eq = nothing, non_negative = true, bounds = nothing,
               replace_value = NaN, tolerance = sqrt(eps(Float64)),
               cond_tolerance = nothing, slack_sign = true, kwargs...)
```

**LPPinv Keywords:**

`c` : *AbstractVector* of length *p*, optional \
Objective function coefficients. Accepted for API parity with pylppinv (and `scipy.optimize.linprog`); not used by CLSP (the objective is not optimized).

`A_ub` : *AbstractMatrix* of size *i* × *p*, optional \
Matrix for inequality constraints `A_ub`·x ≤ `b_ub`. Each row receives a slack variable s\_i (S\_ii = +1). A vector is read as a single row.

`b_ub` : *AbstractVector* of length *i*, optional \
Right-hand side vector for inequality constraints. Rows with `Inf` impose no restriction and are dropped; `-Inf` throws an `LPPinvError` (no x satisfies `A_ub`[i, :]·x ≤ −Inf); `NaN` throws a `CLSPError`.

`A_eq` : *AbstractMatrix* of size *j* × *p*, optional \
Matrix for equality constraints `A_eq`·x = `b_eq`. A vector is read as a single row.

`b_eq` : *AbstractVector* of length *j*, optional \
Right-hand side vector for equality constraints. ±`Inf` throws an `LPPinvError`; `NaN` throws a `CLSPError`.

`non_negative` : *Bool*, default = `true` \
If `true`, a missing (`nothing`) lower bound is replaced by 0, and negative bounds throw an `LPPinvError`. If `false`, no default non-negativity is applied.

`bounds` : `nothing`, `(low, high)`, a vector of pairs or a *p* × 2 *matrix*, optional \
Bounds on the variables, passed to `CLSPModels.clsp` as `bounds` and enforced exactly in both steps (bounded-variable least squares in Step 1, constraints in Step 2):

- a single pair `(low, high)` (or `[low, high]` or a 1 × 2 matrix) is applied to all variables; a vector of pairs or a matrix gives one pair per variable (or a single pair);
- `nothing` denotes a missing side: a missing lower bound becomes 0 if `non_negative = true`, a missing upper bound is unbounded;
- ±`Inf` denotes an unbounded side; a `-Inf` lower bound (or any negative bound) requires `non_negative = false`;
- low = high fixes a variable; low ≤ high is required (a `NaN` bound is passed to CLSPModels.jl, which throws a `CLSPError`);
- a number beyond the `Float64` range (e.g. `big(10)^400`; Julia does not parse the literal `1e400`) becomes ±`Inf`, i.e. an unbounded side, as rlppinv reads `1e400` as `Inf`; `-big(10)^400` is therefore a negative bound (pylppinv 5.1.0 rejects the integer `10**400`, which has no float value: "bounds must be numbers within the float range.").

If `nothing`, the bounds default to `(0, nothing)` for each variable (non-negativity) or, with `non_negative = false`, to no bounds. Empty tuples and vectors (`()`, `Float64[]`) and zero-row matrices throw an `LPPinvError`, even with `non_negative = false`; use `nothing` for default bounds.

`replace_value` : *Real*, `NaN` or `nothing`, default = `NaN` \
Final replacement value for any component of the returned `model.x` that violates the specified bounds by more than the given tolerance. Since the bounds are enforced exactly by CLSP, this is only a safeguard (`model.status["bound_error"]` reports the largest bound violation, 0 in practice). If `nothing`, no component is replaced. A number beyond the `Float64` range (e.g. `big(10)^400`) is used as ±`Inf`, as rlppinv reads `1e400`.

`tolerance` : *Real*, default = `sqrt(eps(Float64))` \
Tolerance of CLSP (passed as `tolerance`: the bound and KKT tolerances of the bounded first step and the bound tolerance of the second-step verification, tol\_v = sqrt(`tolerance`) · s\_u, where s\_u = ‖zhat‖\_∞ (else ‖zhat0‖\_∞) is the scale of the unknowns) and of the bounds in `replace_value`. `nothing` is the default.

`cond_tolerance` : *Real* or `nothing`, default = `nothing` \
Singular-value cutoff for the custom condition number function. If `nothing`, the implementation uses an internal relative cutoff of `1e-14`.

`slack_sign` : *Bool*, default = `true` \
If `true`, the slacks of the inequality rows must be ≥ 0 (CLSPModels.jl's `slack_sign`), so that each row `A_ub`[i, :]·x ≤ `b_ub`[i] is free on its feasible side and a least-squares row on its infeasible side. If `false`, the slacks are free and the inequality rows impose no restriction (Example 3).

Please note that either `A_ub` and `b_ub` or `A_eq` and `b_eq` must be provided.

**CLSP Keywords** (passed via `kwargs...` to `CLSPModels.clsp`; see the [CLSPModels.jl README](https://github.com/econcz/CLSPModels.jl)): \
`r` : *Integer*, default = `1` \
Number of refinement iterations. Since LPPinv has no model rows (`M`), the refinement has no effect (`model.r` = 1).

`Z` : *AbstractMatrix* or `nothing`, default = `nothing` \
A symmetric idempotent matrix (projector) on z = (x, s) for the Bott–Duffin inverse, of size (p + i) × (p + i) (after dropping the rows with `b_ub` = `Inf`). With bounds or signed slacks, `Z` must be diagonal (0/1), and the coordinates excluded by `Z` must admit 0.

`rcond` : *Real* or *Bool*, default = `false` \
Relative cutoff on the singular values of `A`·`Z`, which defines `A`\_k (used in both steps). `false`: sqrt(max(size(`A`)) · eps); `true`: `tolerance`; a number: the given cutoff. A discarded singular value is treated as an exact zero.

`iteration_limit` : *Integer*, default = `50` \
Maximum number of passes of the bounded first step, after which the Clarabel fallback is used.

`final` : *Bool*, default = `true` \
If `true`, the second step is solved: z minimizes a weighted L1/L2 norm around the unbounded first-step estimate `zhat0` subject to `A`\_k`z` = w* and to the bounds and slack signs, where w* = `A`\_k`zhat` is the fitted vector of the bounded least-squares problem of the first step. If `false`, `z` = `zhat`.

`alpha` : *Real* or `nothing`, default = `nothing` \
Regularization parameter (weight) in the final convex program, a single value in [0, 1]:

- `α = 0`: Lasso (L1 norm);
- `α = 1`: Tikhonov regularization/Ridge (L2 norm);
- `0 < α < 1`: Elastic Net, whose effect depends on the units of x (see the [limitations of CLSPModels.jl](https://econcz.github.io/CLSPModels.jl/stable/troubleshooting/#limitations)).

If `nothing`, α = 1: the solution is then unique and, for `Z` = I, the minimum-norm point (x, s) among the bounded least-squares solutions. A vector or tuple throws an `LPPinvError` (the selection by NRMSE was removed in pylppinv 5.0.0 and rlppinv 3.0.0, since all α attain the same residual); `missing`, `NaN`, `Inf`, non-numeric and out-of-range values throw a `CLSPError`.

`scale` : *Bool*, default = `false` \
If `true`, the columns of `A`·`Z` are equilibrated in both steps (the minimum-norm selection is then made in the scaled variables). Requires a diagonal (0/1) `Z`.

`solver`, `solver_options...` : optional \
Solver of the second step (*"OSQP"* or *"CLARABEL"*; default: Clarabel for α = 0, OSQP for α = 1 with a Clarabel retry, Clarabel for 0 < α < 1) and its attributes, e.g. `solver = "CLARABEL"` or `eps_abs = 1e-12`; they are stored in `model.solver_args` and reused by the refits of the diagnostics.

The keywords `problem`, `C`, `S`, `M` and `b` are ignored, since LPPinv builds the canonical form itself.

**Returns:** \
The fitted CLSP model (*CLSPModel*; see `?CLSPModels.clsp` and the CLSPModels.jl README for all fields and methods). Selected fields:

`model.x` : *Matrix{Float64}* of size *p* × 1 \
the variables x (`vec(model.x)` gives a vector).

`model.y` : *Vector{Float64}* \
the slacks s of the inequality rows (s = `b_ub` − `A_ub`·x up to the misfit of the rows; empty without `A_ub`).

`model.z`, `model.zhat`, `model.zhat0` : *Vector{Float64}* \
final solution z = (x, s), first-step (bounded least-squares) estimate and unbounded first-step estimate `A`\_k⁺`b` (the anchor of the second step).

`model.A`, `model.b` : *Matrix{Float64}*, *Vector{Float64}* \
canonical matrix [`A_ub` | I; `A_eq` | 0] and right-hand side [`b_ub`; `b_eq`] (without the dropped rows).

`model.x_lb`, `model.x_ub`, `model.bounds`, `model.slack_sign` \
bounds on x as applied (−`Inf`/`Inf` if unbounded), as passed to CLSP (one pair per variable, `nothing` = a missing side), and the sign restriction of the slacks.

`model.rho`, `model.residual` : *Float64* \
smallest residual norm ‖`b` − w*‖₂ under the bounds (0 if the constraints are feasible within the numerical rank of `A`, i.e. on the system retained by the cutoff `rcond`; the original constraints can be feasible with ρ > 0, see Limitations; `nothing` if `final` is `false`) and residual norm ‖`b` − `A``z`‖₂ of the returned z on the original rows (equal to ρ up to solver accuracy unless singular values were discarded).

`model.status` : *Dict{String, Any}* \
statuses of the last solve: the outcome of the bounded first step (`step1`), the source of w* (`rho`), the outcome and solver of the second step (`final`, `solver`, `retry`, `polish`), the bound tolerance of the verification (`tol_v`; every equality row is also checked in its own terms, see the CLSPModels.jl README), the achieved errors (`kkt_error`, `bound_error`, `eq_error`) and `scale` (Example 5). `retry` can list several reasons separated by "; ", and if CLSPModels.jl solves connected blocks of `A` of very different scales apart, `solver` can list one solver per block (e.g. *"OSQP, CLARABEL"*).

`model.fixed`, `model.fixed_at`, `model.rank`, `model.sv_discarded` : *Vector{Bool}*, *Vector{Int}*, *Int*, *Vector{Float64}* \
components of z in the final working set of the first step (fixed at a bound; a free component can also end at a bound: with `A_eq` = I₂, `b_eq` = (2, 1) and bounds (0, 2), x = (2, 1) with no component fixed) and the pass of fixing, effective rank of `A`·`Z` and discarded singular values (sums over the connected blocks if `A` is split).

`model.kappaC`, `model.kappaB`, `model.kappaA` : *Float64* \
spectral κ() for the constraint rows, for *B* = `A`*C\_canon*⁺ and for `A` (without model rows, `A` consists of the constraint rows only).

`model.nrmse`, `model.z_lower`, `model.z_upper`, `model.x_lower`, `model.x_upper`, `model.y_lower`, `model.y_upper` \
NRMSE of the constraint rows and heuristic condition-weighted sensitivity bands (`nrmse_partial` and `r2_partial` are `NaN` without model rows).

The functions `summary()`, `corr()` (row-deletion diagnostics of the constraint rows) and `ttest()` of CLSPModels.jl are available. `cv_alpha()` is not informative for LPPinv, since it holds out model rows, which LPPinv does not have; it returns α = 1 with a warning.

**Errors:** \
An `LPPinvError` (fields `message` and `code`; the counterpart of `LPPinvInputError` in pylppinv and `lppinvError` in rlppinv) is thrown:

- if no complete constraint set (`A_ub`, `b_ub`) or (`A_eq`, `b_eq`) is given;
- if a matrix and its right-hand side have different numbers of rows, or `A_ub` and `A_eq` different numbers of columns;
- if the number of bounds is neither 1 nor the number of variables, or a bound is not a (low, high) pair, and for negative bounds with `non_negative = true`;
- for `b_ub` = `-Inf` or an infinite `b_eq`, and if no row with a finite right-hand side remains;
- for a vector or tuple of α;
- for complex or non-numeric data (e.g. a function or a string as `A_eq`: "A\_eq must be a numeric matrix.") and malformed options.

Errors detected by CLSPModels.jl (e.g. low > high or `NaN` in `bounds`, `NaN` entries, an invalid scalar α or `Z` and a `solver` that is not one string: "solver must be nothing or the name of a solver (a string).") are thrown as `CLSPError`. Both can be caught selectively:

```julia
try
    lppinv(A_ub = [1 0; 0 1], b_ub = [1, -Inf])
catch e
    e isa LPPinvError ? e.message : rethrow()
end
# "b_ub must not contain -Inf (no x satisfies A_ub @ x <= -Inf)."
```

| Message | Cause |
|:---|:---|
| At least one complete constraint set (A\_ub, b\_ub) or (A\_eq, b\_eq) must be provided. | Neither pair is given, or a matrix without its right-hand side (or vice versa). |
| A\_ub and b\_ub must have the same number of rows: …. / A\_eq and b\_eq must have the same number of rows: …. | Non-conformable right-hand side. |
| A\_ub and A\_eq must have the same number of columns: …. | Different numbers of variables. |
| b\_ub must not contain -Inf (no x satisfies A\_ub @ x <= -Inf). / b\_eq must not contain inf or -inf. | An impossible constraint; it is not dropped, since that would hide the infeasibility (the messages of pylppinv). |
| At least one constraint with a finite right-hand side must be provided. | All rows have `b_ub` = `Inf`. |
| Bounds length … does not match number of variables …. / Each bounds element must be a (low, high) pair. | Malformed `bounds`, including empty tuples and vectors and zero-row matrices. |
| Negative lower or upper bounds are not allowed in linear programs. | A negative bound (including `-Inf` and a number below the `Float64` range, e.g. `-big(10)^400`) with `non_negative = true`; use `non_negative = false`. |
| alpha must be a single value in [0, 1]; selection by NRMSE was removed in 5.0.0. | A vector or tuple of α (the version refers to pylppinv/pyclsp 5.0.0, i.e. rlppinv 3.0.0). |
| non\_negative must be true or false. / slack\_sign must be true or false. / replace\_value must be nothing, NaN or a number. | A malformed scalar option (e.g. `missing` or a vector; for `replace_value`, also a `Bool`). |
| A\_ub must be real, not complex. / A\_ub must be a numeric matrix. / b\_ub must be a numeric vector. (likewise `A_eq`, `b_eq`) | Complex data, or data that cannot be read as a matrix or a vector, e.g. a function, a string, a `Date`, a vector of vectors or `missing` entries. |
