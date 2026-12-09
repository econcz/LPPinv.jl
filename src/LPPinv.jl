"""
    LPPinv

Linear Programming via Regularized Least Squares (LPPinv): an estimator for
underdetermined, ill-posed or infeasible linear programs, A_ub·x ≤ b_ub,
A_eq·x = b_eq, x ≥ 0 (or other bounds). The constraints are solved as one
canonical system by the CLSP estimator (CLSPModels.jl) with signed inequality
slacks; an objective c is accepted but not optimized.

A Julia port of rlppinv 3.1.0 (the methodology of pylppinv 5.1.0) on
CLSPModels.jl 1.0.0; see [`lppinv`](@ref).
"""
module LPPinv

using LinearAlgebra
import CLSPModels
import CLSPModels: CLSPModel

export LPPinvError, lppinv

"""
    LPPinvError(message = "An error occurred in LPPinv"; code = nothing)

Exception type of the input errors of [`lppinv`](@ref): malformed or
incompatible inputs are thrown as an `LPPinvError` (the counterpart of
`LPPinvInputError` in the Python package pylppinv and of the condition class
`lppinvError` in the R package rlppinv). The exception has the fields
`message` (a `String`) and `code` (`nothing` unless an error code is given,
else an `Int` or a `String`); `showerror` prints
`LPPinvError: <message>` followed by ` [Code: <code>]` if a code is given.
It can be caught selectively, e.g.
`try lppinv(...) catch e; e isa LPPinvError || rethrow(); ... end`.

Errors detected by the underlying CLSP estimator (e.g. lo > hi in `bounds`,
`NaN` entries, an invalid scalar `alpha` or `Z`) are thrown as a
`CLSPModels.CLSPError` by CLSPModels.jl, for instance:
- `bounds must be nothing, a (lo, hi) pair, or a sequence of 2 (or 1) (lo, hi) pairs with lo ≤ hi.`
  (low > high or a `NaN` bound; the numbers depend on the problem);
- `C, S, M, Q and b must be finite (no NaN or inf).` (a `NaN` in `b_ub` or
  `b_eq`);
- `alpha must be a single value in [0, 1], got 2.` (an invalid scalar α);
- `solver must be nothing or the name of a solver (a string).`

Warnings are issued only by CLSPModels.jl (a bounded first step that did not
converge, a second step that fell back to `zhat`, rows of a connected block
of the canonical matrix that differ in scale by more than 10¹²; see
*Warnings and troubleshooting* in [`lppinv`](@ref)); the outcome of a fit
is recorded in its `status`.

# Messages
The messages of the `LPPinvError`s thrown by [`lppinv`](@ref) (the messages
of pylppinv; "…" stands for the numbers of the problem):
- `At least one complete constraint set (A_ub, b_ub) or (A_eq, b_eq) must be provided.`:
  neither pair is given, or a matrix without its right-hand side (or vice
  versa).
- `A_ub and b_ub must have the same number of rows: … vs ….` /
  `A_eq and b_eq must have the same number of rows: … vs ….`:
  a non-conformable right-hand side.
- `A_ub and A_eq must have the same number of columns: … vs ….`:
  different numbers of variables.
- `b_ub must not contain -Inf (no x satisfies A_ub @ x <= -Inf).` /
  `b_eq must not contain inf or -inf.`: an impossible constraint; it is not
  dropped, since that would hide the infeasibility (rlppinv writes `%*%`
  and `Inf`/`-Inf`).
- `At least one constraint with a finite right-hand side must be provided.`:
  all rows have `b_ub` = `Inf`.
- `Bounds length … does not match number of variables ….` /
  `Each bounds element must be a (low, high) pair.`: malformed `bounds`,
  including empty tuples and vectors (`()`, `Float64[]`), zero-row matrices,
  matrices without two columns, pairs of length other than 2, `Bool` or
  non-numeric sides (use `nothing` for default bounds).
- `Negative lower or upper bounds are not allowed in linear programs.`:
  a negative bound (including `-Inf` and a number below the `Float64`
  range, e.g. `-big(10)^400`, which becomes `-Inf`) with
  `non_negative = true`; use `non_negative = false`.
- `alpha must be a single value in [0, 1]; selection by NRMSE was removed in 5.0.0.`:
  a vector or tuple of α (the version refers to pylppinv/pyclsp 5.0.0,
  i.e. rlppinv 3.0.0).
- `non_negative must be true or false.` / `slack_sign must be true or false.` /
  `replace_value must be nothing, NaN or a number.`: a malformed scalar
  option (e.g. `missing` or a vector; for `non_negative` and `slack_sign`,
  also an integer other than 0 or 1; for `replace_value`, also a `Bool` or
  a string).
- `A_ub must be a numeric matrix.` / `A_eq must be a numeric matrix.` /
  `b_ub must be a numeric vector.` / `b_eq must be a numeric vector.`:
  data that cannot be read as a matrix or a vector, e.g. a function, a
  string, a `Dict`, a `Date`, a vector of row vectors (rlppinv: a list of
  rows) or `missing` entries.
- `A_ub must be real, not complex.` / `A_eq must be real, not complex.` /
  `b_ub must be real, not complex.` / `b_eq must be real, not complex.`:
  complex data, also with zero imaginary parts (they are not made real).

The constructor's default message, `An error occurred in LPPinv`, is not
used by `lppinv()`. The R-specific messages of rlppinv (unnamed arguments
in `...`, unevaluated expressions, factors, dates and ragged lists of rows)
have no counterpart: a positional argument to the keyword-only `lppinv()`
throws a `MethodError`, and the other cases are covered by the messages
above.

# Examples
```julia
using LPPinv
e = try
    lppinv(A_ub = [1.0 0.0; 0.0 1.0], b_ub = [1.0, -Inf])
catch err
    err
end
e isa LPPinvError        # true
# "b_ub must not contain -Inf (no x satisfies A_ub @ x <= -Inf)."
e.message
e.code === nothing       # true
sprint(showerror, LPPinvError("m"; code = 7))   # "LPPinvError: m [Code: 7]"
```

# See also
[`lppinv`](@ref), `CLSPModels.CLSPError`, `CLSPModels.clsp`
"""
struct LPPinvError <: Exception
    message::String
    code::Union{Nothing, Int, String}
end
LPPinvError(message::AbstractString = "An error occurred in LPPinv";
            code = nothing) = LPPinvError(String(message), code)
Base.showerror(io::IO, e::LPPinvError) =
    print(io, "LPPinvError: ", e.message,
          e.code === nothing ? "" : " [Code: $(e.code)]")

# a right-hand side as a vector (a scalar, a vector or a matrix with one row
# or one column)
function _rhs(b, name)
    b isa Union{AbstractArray{<:Complex}, Complex} &&
        throw(LPPinvError("$name must be real, not complex."))
    b isa Real && !(b isa Bool) && return [Float64(b)]
    b isa AbstractMatrix && min(size(b)...) <= 1 && (b = vec(b))
    (b isa AbstractVector && all(v -> v isa Real, b)) ||
        throw(LPPinvError("$name must be a numeric vector."))
    Vector{Float64}(b)
end

# a constraint matrix (a vector is one row)
function _rows(A, name)
    A isa Union{AbstractArray{<:Complex}, Complex} &&
        throw(LPPinvError("$name must be real, not complex."))
    A isa AbstractVector && (A = reshape(A, 1, :))
    (A isa AbstractMatrix && all(v -> v isa Real, A)) ||
        throw(LPPinvError("$name must be a numeric matrix."))
    Matrix{Float64}(A)
end

# bounds as n_vars (low, high) pairs of Float64 (or nothing): a missing low
# is 0 if non_negative, else unbounded, a missing high is unbounded; a
# number beyond the Float64 range (e.g. big(10)^400) becomes ±Inf, an
# unbounded side, as R reads 1e400; a NaN bound is passed on to CLSP, which
# throws a CLSPError
function _lp_bounds(bounds, n_vars::Int, non_negative::Bool)
    msg  = "Each bounds element must be a (low, high) pair."
    lo0  = non_negative ? 0.0 : nothing
    one(v) = v === nothing || (v isa Real && !(v isa Bool))
    ispair(v) = (v isa Union{Tuple, AbstractVector}) && length(v) == 2 &&
                all(one, v)
    bounds === nothing && (bounds = (lo0, nothing))
    pairs = if bounds isa AbstractMatrix
                size(bounds, 2) == 2 || throw(LPPinvError(msg))
                Any[Tuple(bounds[k, :]) for k in axes(bounds, 1)]
            elseif ispair(bounds)
                Any[bounds]
            elseif bounds isa Union{Tuple, AbstractVector}
                collect(Any, bounds)
            else
                throw(LPPinvError(msg))
            end
    all(ispair, pairs) || throw(LPPinvError(msg))
    (length(pairs) == 1 || length(pairs) == n_vars) ||
        throw(LPPinvError("Bounds length $(length(pairs)) does not match " *
                          "number of variables $n_vars."))
    length(pairs) == 1 && (pairs = fill(pairs[1], n_vars))
    side(v) = v === nothing ? nothing : Float64(v)
    pairs = [(side(p[1]), side(p[2])) for p in pairs]
    non_negative && any(p -> any(v -> v !== nothing && !isnan(v) && v < 0, p),
                        pairs) &&
        throw(LPPinvError("Negative lower or upper bounds are not allowed " *
                          "in linear programs."))
    [(p[1] === nothing ? lo0 : p[1], p[2]) for p in pairs]
end

"""
    lppinv(; c = nothing, A_ub = nothing, b_ub = nothing, A_eq = nothing,
           b_eq = nothing, non_negative = true, bounds = nothing,
           replace_value = NaN, tolerance = sqrt(eps(Float64)),
           cond_tolerance = nothing, slack_sign = true, kwargs...)

`lppinv()` solves a linear program by the CLSP estimator and returns the
fitted `CLSPModel`. The constraints `A_ub`·x ≤ `b_ub` and `A_eq`·x = `b_eq`
form the constraint rows of a general CLSP problem: each inequality row
receives a slack s ≥ 0, so that `A` = [`A_ub` I; `A_eq` 0], z = (x, s) and
`b` = (`b_ub`, `b_eq`), with `bounds` on x (x ≥ 0 by default).

# Methods
- **Soft rows.** All rows of `A` are least-squares rows: if the constraints
  are feasible within the numerical rank of `A`, they are met up to the
  tolerance; otherwise, they are traded off against each other. Only the
  bounds on x and the signs of the slacks are enforced exactly. An
  inequality row is free on its feasible side (s ≥ 0 absorbs the gap) and
  a least-squares row on its infeasible side (s = 0).
- **Two steps.** Step 1 fits the rows by bounded-variable least squares on
  `A`\\_k, i.e. `A` with the singular values at or below the cutoff `rcond`
  set to zero. Step 2 keeps this fit and selects, among the equally
  well-fitting solutions, the one closest to the unbounded estimate
  `zhat0` (for α = 1, the minimum-norm point (x, s)).
- **Not an LP solver.** The objective `c` is not optimized. For the default
  α = 1 and `Z` = I, the result is the minimum-norm point (x, s) among the
  bounded least-squares solutions: the minimum-norm feasible point for
  constraints feasible within the numerical rank (`rcond`) of `A`, a
  feasible but in general not an optimal point of the LP, or the
  minimum-norm least-squares compromise between the constraint rows for
  infeasible ones.
- **ρ and residual.** `model.rho` = ‖`b` − w*‖₂ is the smallest residual of
  the system retained by the cutoff under the bounds (0 if the constraints
  are feasible within the numerical rank of `A`), `model.residual` that of
  the returned z on the original `A`; they agree (up to solver accuracy)
  unless singular values were discarded.

See the README of LPPinv.jl and the CLSPModels.jl README for the details.

# Details
The constraints are written as

```text
[ A_ub  I ] [ x ]   [ b_ub ]
[ A_eq  0 ] [ s ] = [ b_eq ],
```

i.e. a general CLSP problem (`problem = "general"`) with `C` = [`A_ub`;
`A_eq`] and `S` = [I; 0] (S\\_ii = +1 encodes "≤"), where s are the slacks
of the inequality rows. The bounds on x (x ≥ 0 by default) and the sign of
the slacks (s ≥ 0, `slack_sign = true`) are passed to
`CLSPModels.clsp` as `bounds` and `slack_sign`. They are enforced exactly
in both steps of CLSP (bounded-variable least squares in Step 1,
constraints in Step 2):

```text
Step 1:  zhat ∈ argmin ‖b − A_k z‖₂   subject to   lb ≤ x ≤ ub,   s ≥ 0
Step 2:  z*   = argmin (1 − α)‖z − zhat0‖₁ + α‖z − zhat0‖₂²
                subject to   A_k z = w*,   lb ≤ x ≤ ub,   s ≥ 0
```

Here `A`\\_k is `A` with the singular values below the cutoff `rcond` set
to zero, zhat0 = `A`\\_k⁺`b` is the unbounded estimate (the anchor of
Step 2) and w* = `A`\\_k·zhat is the fitted vector of Step 1, which Step 2
keeps fixed. Step 1 is solved by bounded-variable least squares
(Lawson–Hanson, Stark–Parker), verified by the full KKT conditions, with a
bounded least-squares fallback solved by Clarabel; Step 2 is solved through
JuMP by OSQP (α = 1, with a Clarabel retry) or Clarabel (α < 1) and
verified.

The rows themselves are least-squares rows. If the constraints are
feasible within the numerical rank, they are met up to the numerical
tolerance (`rho` = 0); if they are infeasible, the misfit of the rows is
traded off in least squares (`rho` > 0), and an individual row may still be
met exactly (for the rows x₁ = 0, x₁ = 2 and x₂ = 3, the fit is (1, 3)). An
inequality row is free on its feasible side (its slack absorbs the
difference) and a least-squares row on its infeasible side.

For α = 1 (the default), Step 2 returns the minimum-norm point (x, s), i.e.
the point with the smallest ‖x‖₂² + ‖s‖₂² among the bounded least-squares
solutions. All α attain the same residual `rho`; α only selects among the
equally well-fitting solutions (for α = 0, the Lasso minimizer need not be
unique, and the solver returns one of them).

`model.fixed` is the final working set of Step 1 (the components of z,
x followed by s, fixed at a bound by the active-set method), not the set of
binding bounds: with `A_eq` = I₂, `b_eq` = (2, 1) and bounds (0, 2), the
fit is x = (2, 1) with no component fixed, although x₁ is at its upper
bound.

Rows with `b_ub = Inf` impose no restriction and are dropped together with
their slacks. `b_ub = -Inf` (no x satisfies the row) and an infinite
`b_eq` throw an [`LPPinvError`](@ref); `NaN` right-hand sides are passed to
`CLSPModels.clsp`, which throws a `CLSPError`.

Version 1.0.0 of LPPinv.jl is a port of version 3.1.0 of the R package
rlppinv, which implements the methodology of version 5.1.0 of the Python
package pylppinv (based on pyclsp 5.1.0), on top of CLSPModels.jl 1.0.0 (a port
of rclsp 3.1.0).

# LPPinv Keywords
- `c` (*AbstractVector* of length *p*, optional): Objective function
  coefficients. Accepted for API parity with pylppinv (and
  `scipy.optimize.linprog`) but not used (the objective is not optimized).
- `A_ub` (*AbstractMatrix* of size *i* × *p*, optional): Matrix of the
  inequality constraints `A_ub`·x ≤ `b_ub`. Each row receives a slack
  variable s\\_i (S\\_ii = +1). A vector is read as a single row.
- `b_ub` (*AbstractVector* of length *i*, optional): Right-hand side of the
  inequality constraints. Rows with `Inf` impose no restriction and are
  dropped together with their slacks; `-Inf` throws an `LPPinvError` (no x
  satisfies `A_ub`[i, :]·x ≤ −Inf); `NaN` throws a `CLSPError`.
- `A_eq` (*AbstractMatrix* of size *j* × *p*, optional): Matrix of the
  equality constraints `A_eq`·x = `b_eq`. A vector is read as a single row.
- `b_eq` (*AbstractVector* of length *j*, optional): Right-hand side of the
  equality constraints. ±`Inf` throws an `LPPinvError`; `NaN` throws a
  `CLSPError`.
- `non_negative` (*Bool*, default = `true`): If `true`, a missing lower
  bound is replaced by 0, and negative bounds throw an `LPPinvError`. If
  `false`, no default non-negativity is applied.
- `bounds` (`nothing`, `(low, high)`, a vector of pairs or a *p* × 2
  matrix, optional): Bounds on the variables, passed to `CLSPModels.clsp` and
  enforced exactly in both steps (bounded-variable least squares in Step 1,
  constraints in Step 2). Details:
  - a single pair `(low, high)` applies to all variables; a vector of pairs
    or a matrix gives one pair per variable (or a single pair);
  - `nothing` denotes a missing side (a missing lower bound is 0 if
    `non_negative = true`, a missing upper bound is unbounded), and ±`Inf`
    an unbounded side; a `-Inf` lower bound (or any negative bound)
    requires `non_negative = false`;
  - low = high fixes a variable; low ≤ high is required (a `NaN` bound is
    passed to CLSPModels.jl, which throws a `CLSPError`);
  - a number beyond the `Float64` range (e.g. `big(10)^400`) becomes ±`Inf`,
    i.e. an unbounded side, as rlppinv reads `1e400` (Julia does not parse
    the literal `1e400`; pylppinv 5.1.0 rejects `10**400`), so that
    `-big(10)^400` is a negative bound;
  - if `nothing`, the default is `(0, nothing)` for each variable
    (non-negativity) or, with `non_negative = false`, no bounds.
- `replace_value` (*Real*, `NaN` or `nothing`, default = `NaN`): Value that
  replaces every component of the returned `model.x` that violates its
  bounds by more than `tolerance`. Since CLSP enforces the bounds exactly,
  this is only a safeguard (`model.status["bound_error"]` reports the
  largest bound violation, 0 in practice). If `nothing`, no component is
  replaced. A number beyond the `Float64` range (e.g. `big(10)^400`) is
  used as ±`Inf`, as rlppinv reads `1e400`.
- `tolerance` (*Real*, default = `sqrt(eps(Float64))`): Tolerance of CLSP
  (passed as `tolerance`: e.g. the bound and KKT tolerances of the bounded
  first step and the bound tolerance of the second-step verification,
  tol\\_v = sqrt(`tolerance`)·s\\_u, where s\\_u = ‖zhat‖\\_∞ (else
  ‖zhat0‖\\_∞) is the scale of the unknowns) and of the bound check of
  `replace_value`.
- `cond_tolerance` (*Real* or `nothing`, default = `nothing`):
  Singular-value cutoff of the condition numbers (relative to the largest
  singular value). If `nothing`, an internal relative cutoff of `1e-14` is
  used.
- `slack_sign` (*Bool*, default = `true`): If `true`, the slacks of the
  inequality rows must be ≥ 0 (`slack_sign` of CLSPModels.jl), so that each row
  `A_ub`[i, :]·x ≤ `b_ub`[i] is free on its feasible side and a
  least-squares row on its infeasible side. If `false`, the slacks are free
  and the inequality rows impose no restriction (Example 3 of the README).

Either `A_ub` and `b_ub` or `A_eq` and `b_eq` (or both pairs) must be
provided.

# CLSP Keywords
Passed via `kwargs...` to `CLSPModels.clsp` (see the
[CLSPModels.jl README](https://github.com/econcz/CLSPModels.jl)):
- `r` (*Integer*, default = `1`): Number of refinement iterations. Since
  LPPinv has no model rows (`M`), the refinement has no effect
  (`model.r` = 1).
- `Z` (*AbstractMatrix* or `nothing`, default = `nothing`): A symmetric
  idempotent matrix (projector) on z = (x, s) for the Bott–Duffin inverse,
  of size (p + i) × (p + i) (after dropping the rows with `b_ub` = `Inf`).
  With bounds or signed slacks, `Z` must be diagonal (0/1), and the
  coordinates excluded by `Z` must admit 0.
- `rcond` (*Real* or *Bool*, default = `false`): Relative cutoff on the
  singular values of `A`·`Z` that defines `A`\\_k (used in both steps).
  `false`: sqrt(max(size(`A`))·eps); `true`: `tolerance`; a number: the
  given cutoff. A discarded singular value is treated as an exact zero.
- `iteration_limit` (*Integer*, default = `50`): Maximum number of passes
  of the bounded first step, after which the Clarabel fallback is used.
- `final` (*Bool*, default = `true`): If `true`, the second step is solved:
  z minimizes a weighted L1/L2 norm around the unbounded first-step
  estimate `zhat0` subject to `A`\\_k`z` = w* and to the bounds and slack
  signs, where w* = `A`\\_k`zhat` is the fitted vector of the bounded
  least-squares problem of the first step. If `false`, `z` = `zhat`.
- `alpha` (*Real* or `nothing`, default = `nothing`): Regularization
  parameter (weight) of the second step, a single value in [0, 1]:
  - α = 0: Lasso (L1 norm);
  - α = 1: Tikhonov regularization/Ridge (L2 norm);
  - 0 < α < 1: Elastic Net, whose effect depends on the units of x (see
    the limitations of CLSPModels.jl).

  If `nothing`, α = 1: the solution is then unique and, for `Z` = I, the
  minimum-norm point (x, s) among the bounded least-squares solutions. A
  vector or tuple throws an `LPPinvError` (the selection by NRMSE was
  removed in pylppinv 5.0.0, since all α attain the same residual); `NaN`,
  `Inf`, non-numeric and out-of-range values throw a `CLSPError`.
- `scale` (*Bool*, default = `false`): If `true`, the columns of `A`·`Z`
  are equilibrated in both steps (the minimum-norm selection is then made
  in the scaled variables). Requires a diagonal (0/1) `Z`.
- `solver`, `solver_options...` (optional): Solver of the second step
  (*"OSQP"* or *"CLARABEL"*; by default Clarabel for α < 1 and OSQP for
  α = 1, with a Clarabel retry) and its attributes, e.g.
  `solver = "CLARABEL"` or `eps_abs = 1e-12`.

The keywords `problem`, `C`, `S`, `M` and `b` are set by LPPinv, which
builds the canonical form itself.

# Returns
The fitted CLSP model (*CLSPModel*; see the CLSPModels.jl README for all fields
and methods). Selected fields:
- `model.x` (*Matrix{Float64}* of size *p* × 1): the variables x
  (`vec(model.x)` gives a vector).
- `model.y` (*AbstractVector*): the slacks s of the inequality rows
  (s = `b_ub` − `A_ub`·x up to the misfit of the rows; empty without
  `A_ub`).
- `model.z`, `model.zhat`, `model.zhat0` (*AbstractVector*): the final
  solution z = (x, s), the first-step (bounded least-squares) estimate and
  the unbounded first-step estimate `A`\\_k⁺`b` (the anchor of the second
  step).
- `model.A`, `model.b` (*AbstractMatrix*, *AbstractVector*): the canonical
  matrix [`A_ub` I; `A_eq` 0] and the right-hand side [`b_ub`; `b_eq`]
  (without the dropped rows).
- `model.x_lb`, `model.x_ub`, `model.bounds`, `model.slack_sign`: the
  bounds on x as applied (−`Inf`/`Inf` if unbounded) and as passed to CLSP
  (one pair per variable); the sign restriction of the slacks.
- `model.rho`, `model.residual`: the smallest residual norm ‖`b` − w*‖₂ of
  the retained system under the bounds (0 if the constraints are feasible
  within the numerical rank of `A`; `nothing` if `final` is `false`) and
  the residual norm ‖`b` − `A``z`‖₂ of the returned z.
- `model.status` (*Dict*): statuses of the last solve: the outcome of the
  bounded first step (`step1`), the source of w* (`rho`), the outcome and
  solver of the second step (`final`, `solver`, `retry`, `polish`), the
  bound tolerance of the verification (`tol_v`; every equality row is also
  checked in its own terms), the achieved errors (`kkt_error`,
  `bound_error`, `eq_error`) and `scale` (Example 5 of the README).
- `model.fixed`, `model.fixed_at`, `model.rank`, `model.sv_discarded`: the
  components of z in the final working set of the first step (fixed at a
  bound; a free component can also end at a bound) and the pass at which
  each was fixed, the effective rank of `A`·`Z` and the discarded singular
  values.
- `model.kappaC`, `model.kappaB`, `model.kappaA`: spectral κ() of the
  constraint rows, of *B* = `A`·*C\\_canon*⁺ and of `A` (without model rows,
  `A` consists of the constraint rows only).
- `model.nrmse`, `model.z_lower`, `model.z_upper`, `model.x_lower`,
  `model.x_upper`, `model.y_lower`, `model.y_upper`: the NRMSE of the
  constraint rows and the heuristic condition-weighted sensitivity bands
  (`nrmse_partial` and `r2_partial` are `NaN` without model rows).

`summary()`, `corr()` (row-deletion diagnostics of the constraint rows) and
`ttest()` of CLSPModels.jl apply to the model. `cv_alpha()` holds out model rows,
which LPPinv does not have, so it is not informative and returns α = 1 with
a warning.

# Warnings and troubleshooting
LPPinv issues no warnings of its own. The warnings of a fit come from
CLSPModels.jl as `@warn` log records, with these texts ("…" stands for the
details of the fit):
- `Bounded least-squares active set did not converge (…); using Clarabel BVLS`:
  the bounded first step did not converge (a cycle, `iteration_limit`
  passes or a failed KKT verification); the Clarabel fallback solved the
  problem and passed the same verification (`status["step1"]` =
  *"bvls fallback"*).
- `Bounded least-squares active set did not converge (…; Clarabel BVLS: …); the last feasible estimate is kept`:
  both methods failed; zhat is the last feasible point of the active-set
  method, not a verified minimizer (`status["step1"]` =
  `"not converged: <reason>"`).
- `Step 2 failed (…); falling back to zhat`: the second step was not
  accepted after its retries; z = zhat (`status["final"]` =
  `"fallback: <reason>"`), and only the selection by α is lost.
- `the rows of a connected block of A differ in scale by a factor of … (> 1e+12): its small rows are met only to the rounding of its large ones, and their fit may be inaccurate`:
  rows of a connected block of `A` differ in scale by more than 10¹² (the
  supported range of CLSPModels.jl 1.0.0); the small rows are met only to the
  rounding of the large ones, also when the status is *"optimal"*. Check
  them (e.g. `A_eq * vec(model.x) .- b_eq`) or measure the large and the
  small quantities in units closer to each other.
- `cv_alpha() is not informative (no M rows); best = 1.0`: `cv_alpha()`
  holds out model rows, which LPPinv does not build.

See the section *Warnings and Troubleshooting* of the CLSPModels.jl README for
their meaning and remedies (e.g. `scale = true` for columns of very
different magnitude, another `solver`, a larger `iteration_limit` or
`rcond`). The reliable way to check a fit programmatically is
`model.status`; `with_logger(NullLogger()) do … end` (from `Logging`)
silences the warnings, and a custom logger can turn them into errors.

# Errors
An [`LPPinvError`](@ref) (fields `message` and `code`) is thrown for
invalid inputs: no complete constraint set, non-conformable matrices and
right-hand sides, `b_ub = -Inf` or an infinite `b_eq`, no row with a finite
right-hand side, malformed or negative (with `non_negative = true`)
`bounds`, a vector or tuple of α, malformed options and complex or
non-numeric data. Its docstring lists every message. Errors detected by
CLSPModels.jl (e.g. low > high or `NaN` in `bounds`, `NaN` in `b_ub`, an invalid
scalar α or `Z`) are thrown as `CLSPError`. A positional argument throws a
`MethodError` (all arguments are keywords).

```julia
using LPPinv
try
    lppinv(A_ub = [1 0; 0 1], b_ub = [1, -Inf])
catch e
    e isa LPPinvError ? e.message : rethrow()
end
# "b_ub must not contain -Inf (no x satisfies A_ub @ x <= -Inf)."
```

# Limitations
- **The objective is not optimized.** `c` is accepted for API parity with
  pylppinv but is not used. For constraints feasible within the numerical
  rank, LPPinv returns the minimum-norm feasible point (α = 1) or the
  feasible point closest to the anchor `zhat0` in the L1/L2 sense (α < 1),
  not the optimum of the LP. For the LP optimum, use an LP solver (e.g.
  HiGHS through JuMP).
- **Soft constraint rows.** The inequality and equality rows are
  least-squares rows: for infeasible constraints, they are traded off
  against each other, and an individual row may still be met exactly. A
  hard-constraint mode is not implemented in CLSPModels.jl. Only the bounds on x
  and the signs of the slacks are enforced exactly. A large row weight
  approximates a hard row at the cost of a larger κ(`A`).
- **The norm includes the slacks.** The minimum-norm selection of Step 2
  (α = 1) minimizes ‖x‖² + ‖s‖², not ‖x‖² alone, so the result depends on
  how the inequality rows are scaled (with `scale = true`, it is made in
  the scaled variables).
- **Numerical rank.** All steps use `A`\\_k, so a singular value below the
  cutoff `rcond` is treated as an exact zero, and ρ is the smallest
  residual only within the numerical range of `A`. A feasible but
  ill-conditioned system can therefore be returned with ρ > 0: with
  `A_eq` = diag(1, 10⁻⁹) and `b_eq` = (1, 2), the default fit is x = (1, 0)
  with ρ = 2 and the status *"optimal"*, although x = (1, 2·10⁹) is
  feasible (here, `rcond = 0` or `scale = true` recovers it). Check the
  residuals of the original rows (`model.residual`).
- **Accuracy of Step 2.** The second step is verified to the tolerance
  tol\\_v = sqrt(`tolerance`)·s\\_u (feasibility, not optimality); values
  near an active bound may differ from the exact minimizer of Step 2 by a
  small multiple of the solver tolerance. A polished solution
  (`status["polish"]` = `true`, with a diagonal `Z` for every α) is exact
  up to rounding within the supported range of row scales (see the CLSPModels.jl
  README).
- **No model rows.** LPPinv has no model rows, so `r` > 1,
  `nrmse_partial`, `r2_partial`, `ttest(model; partial = true)` and
  `cv_alpha()` have no effect or are not informative.
- **Dense linear algebra.** All matrices are dense, and every solve
  computes an SVD of the (i + j) × (p + i) canonical matrix and builds a
  JuMP model for Step 2, so time and memory grow quickly with the number of
  variables (see the CLSPModels.jl README).

# Examples
LPRLS/QPRLS, based on an underdetermined problem with x ≥ 0 (the random
numbers of `Random.Xoshiro` differ from those of R and numpy, and can
differ between Julia versions):
```julia
using LPPinv, Random, Printf

rng   = Xoshiro(123456789)
# sample (dataset): underdetermined LP/QP matrices and right-hand sides
# that may be inconsistent with them
A_ub  = randn(rng, 50, 500)
A_eq  = randn(rng, 25, 500)
b_ub  = randn(rng, 50)
b_eq  = randn(rng, 25)
model = lppinv(A_ub = A_ub, A_eq = A_eq, b_ub = b_ub, b_eq = b_eq,
               non_negative = true,      # x ≥ 0 (default)
               r = 1,                    # a solution without refinement
               alpha = 1.0)              # unique, minimum-norm (α = 1)

# results
x     = vec(model.x)
println("status: ", model.status["step1"], " / ", model.status["final"])
println("x hat: min = ", round(minimum(x); digits = 4), "  max = ",
        round(maximum(x); digits = 4), "  zeros = ", count(==(0), x))
println("slacks: min = ", round(minimum(model.y); digits = 4))
@printf("rho = %.1e  residual = %.1e\n", model.rho, model.residual)
display(summary(model))
```

An LP whose objective is not optimized (the LP optimum, e.g. by HiGHS, is
the vertex (1.5, 2.5)):
```julia
using LPPinv
# maximize x1 + 2 x2 subject to x1 + x2 ≤ 4, x1 - x2 ≤ 1, x1 + 3 x2 ≤ 9,
# x ≥ 0
c     = [-1.0, -2.0]                     # an LP solver minimizes c'x
model = lppinv(c = c, A_ub = [1 1; 1 -1; 1 3], b_ub = [4, 1, 9])
vec(model.x)                             # [2.0, 2.0], c'x = -6 (LP: -6.5)
model.y                                  # slacks [0.0, 1.0, 1.0]
```

Infeasible constraints (x1 + x2 ≤ 1 and x1 + x2 = 3, x ≥ 0) are traded off
in least squares; a large row weight makes a row nearly binding:
```julia
using LPPinv
for weight in (1.0, 1.0e3)               # weight of the equality row
    model = lppinv(A_ub = [1.0 1.0], b_ub = [1.0],
                   A_eq = weight * [1.0 1.0], b_eq = weight * [3.0])
    println(weight, ": x = ", round.(vec(model.x); digits = 4),
            ", rho = ", round(model.rho; digits = 4),
            ", kappaA = ", round(model.kappaA; digits = 1))
end                                      # x = [1, 1], then [1.5, 1.5]
```

Bounds and slack signs (x1 + x2 + x3 ≤ 2, x1 - x3 = 0.5, x2 = 2.5,
infeasible for x ≥ 0):
```julia
using LPPinv
A_ub = [1.0 1.0 1.0]; b_ub = [2.0]
A_eq = [1.0 0.0 -1.0; 0.0 1.0 0.0]; b_eq = [0.5, 2.5]
for kw in ((;),                                          # x ≥ 0
           (bounds = [(0, nothing), (0, 2), (0.25, 0.25)],),
           (slack_sign = false,),                        # free slack
           (non_negative = false,))                      # x unbounded
    model = lppinv(; A_ub = A_ub, b_ub = b_ub, A_eq = A_eq, b_eq = b_eq,
                   kw...)
    println(round.(vec(model.x); digits = 4), "  s = ",
            round(model.y[1]; digits = 4), "  rho = ",
            round(model.rho; digits = 4))
end
```

Step 2: α selects among the equally well-fitting solutions (row sums
[1, 10, 10] and column sums [1, 10, 11] of a 3 × 3 table X ≥ 0, x = vec(Xᵀ),
trace(X) ≤ 5); all α attain ρ = 0.4082:
```julia
using LPPinv, LinearAlgebra
A_eq = Float64.([kron(I(3), ones(1, 3)); kron(ones(1, 3), I(3))])
b_eq = [1.0, 10.0, 10.0, 1.0, 10.0, 11.0]
A_ub = reshape(Float64.(vec(I(3))), 1, 9)
for a in (0.0, 0.5, 1.0)                 # Lasso, Elastic Net, Ridge
    model = lppinv(A_ub = A_ub, b_ub = [5.0], A_eq = A_eq, b_eq = b_eq,
                   alpha = a)
    println(a, ": rho = ", round(model.rho; digits = 4), ", solver = ",
            model.status["solver"])
    display(round.(permutedims(reshape(vec(model.x), 3, 3)); digits = 4))
end
```

Reading the results: status, Step 1 vs Step 2, summary and a bootstrap
t-test:
```julia
using LPPinv, CLSPModels, LinearAlgebra, Random
rng     = Xoshiro(123456789)
A_ub    = abs.(randn(rng, 10, 40))       # A_ub * x ≥ 0 for x ≥ 0
b_ub    = 1.0 .+ rand(rng, 10)
A_eq    = randn(rng, 5, 40)
b_eq    = A_eq * rand(rng, 40)           # consistent with x ≥ 0
b_ub[1] = -1.0                           # infeasible first row
model   = lppinv(A_ub = A_ub, b_ub = b_ub, A_eq = A_eq, b_eq = b_eq)
for key in sort(collect(keys(model.status)))
    println(rpad(key, 12), ": ", model.status[key])
end
println("rho = ", model.rho, ", ||zhat|| = ", norm(model.zhat),
        ", ||z|| = ", norm(model.z))
display(summary(model))
CLSPModels.ttest(model; sample_size = 30, seed = 123456789)
```

# References
Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step
Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*,
*13*(21), 3476. https://doi.org/10.3390/math13213476

# See also
`CLSPModels.clsp`, [`LPPinvError`](@ref), `CLSPModels.CLSPModel`,
`CLSPModels.ttest`, `CLSPModels.corr`; JuMP and HiGHS for the LP
optimum.
"""
function lppinv(; c = nothing, A_ub = nothing, b_ub = nothing,
                A_eq = nothing, b_eq = nothing, non_negative = true,
                bounds = nothing, replace_value = NaN,
                tolerance = sqrt(eps(Float64)), cond_tolerance = nothing,
                slack_sign = true, kwargs...)
    # nothing: the default, also for the bound check of replace_value
    tolerance === nothing && (tolerance = sqrt(eps(Float64)))
    for (name, v) in (("non_negative", non_negative),
                      ("slack_sign", slack_sign))
        (v isa Bool || (v isa Integer && v in (0, 1))) ||
            throw(LPPinvError("$name must be true or false."))
    end
    replace_value === nothing ||
        (replace_value isa Real && !(replace_value isa Bool)) ||
        throw(LPPinvError("replace_value must be nothing, NaN or a number."))
    # at least one complete constraint set, no matrix without its right-hand
    # side (or vice versa)
    (((A_ub !== nothing && b_ub !== nothing) ||
      (A_eq !== nothing && b_eq !== nothing)) &&
     (A_ub === nothing) == (b_ub === nothing) &&
     (A_eq === nothing) == (b_eq === nothing)) ||
        throw(LPPinvError("At least one complete constraint set (A_ub, " *
                          "b_ub) or (A_eq, b_eq) must be provided."))
    n_vars = 0
    if A_ub !== nothing
        A_ub = _rows(A_ub, "A_ub")
        b_ub = _rhs(b_ub, "b_ub")
        any(v -> v == -Inf, b_ub) &&
            throw(LPPinvError("b_ub must not contain -Inf (no x satisfies " *
                              "A_ub @ x <= -Inf)."))
        size(A_ub, 1) == length(b_ub) ||
            throw(LPPinvError("A_ub and b_ub must have the same number of " *
                              "rows: $(size(A_ub, 1)) vs $(length(b_ub))."))
        n_vars = size(A_ub, 2)                         # number of variables
    end
    if A_eq !== nothing
        A_eq = _rows(A_eq, "A_eq")
        b_eq = _rhs(b_eq, "b_eq")
        any(isinf, b_eq) &&
            throw(LPPinvError("b_eq must not contain inf or -inf."))
        size(A_eq, 1) == length(b_eq) ||
            throw(LPPinvError("A_eq and b_eq must have the same number of " *
                              "rows: $(size(A_eq, 1)) vs $(length(b_eq))."))
        n_vars = size(A_eq, 2)
    end
    A_ub !== nothing && A_eq !== nothing && size(A_ub, 2) != size(A_eq, 2) &&
        throw(LPPinvError("A_ub and A_eq must have the same number of " *
                          "columns: $(size(A_ub, 2)) vs $(size(A_eq, 2))."))
    alpha = get(kwargs, :alpha, nothing)
    alpha isa Union{AbstractArray, Tuple} &&
        throw(LPPinvError("alpha must be a single value in [0, 1]; " *
                          "selection by NRMSE was removed in 5.0.0."))

    # (bounds), (b) Normalize the bounds, construct the right-hand side
    lohi = _lp_bounds(bounds, n_vars, Bool(non_negative))
    b    = vcat(something(b_ub, Float64[]), something(b_eq, Float64[]))

    # (C), (S) Constraint rows [A_ub; A_eq] and slack block [I; 0]
    C = zeros(0, n_vars)
    S = zeros(0, 0)
    if A_ub !== nothing
        C = A_ub
        S = Matrix(1.0I, size(A_ub, 1), size(A_ub, 1))
    end
    if A_eq !== nothing
        C = vcat(C, A_eq)
        S = vcat(S, zeros(size(A_eq, 1), size(S, 2)))
    end

    # (result) Estimation without the rows with b_ub = Inf and their slacks
    finite_rows  = b .!= Inf
    any(finite_rows) ||
        throw(LPPinvError("At least one constraint with a finite " *
                          "right-hand side must be provided."))
    nonzero_cols = vec(sum(S[finite_rows, :] .!= 0; dims = 1)) .> 0
    kw     = Dict{Symbol, Any}(k => v for (k, v) in kwargs
                               if !(k in (:problem, :C, :S, :M, :b)))
    result = CLSPModels.clsp(; problem = "general", C = C[finite_rows, :],
                       S = S[finite_rows, nonzero_cols], b = b[finite_rows],
                       bounds = lohi, slack_sign = Bool(slack_sign),
                       tolerance = tolerance, cond_tolerance = cond_tolerance,
                       kw...)

    # (result) Replace the out-of-bound components of x with replace_value
    _replace_x!(result, replace_value, tolerance)
end

# the components of model.x outside [x_lb - tolerance, x_ub + tolerance]
# replaced with replace_value (nothing: none); x only, not z
function _replace_x!(model::CLSPModel, replace_value, tolerance)
    if replace_value !== nothing
        out = (vec(model.x) .< model.x_lb .- tolerance) .|
              (vec(model.x) .> model.x_ub .+ tolerance)
        model.x[out] .= Float64(replace_value)
    end
    model
end

end # module LPPinv
# an extra line to even the total number
