"""
    LPPinv

Linear Programming via Regularized Least Squares (LPPinv): an estimator for
underdetermined, ill-posed or infeasible linear programs, A_ub·x ≤ b_ub,
A_eq·x = b_eq, x ≥ 0 (or other bounds), solved by the CLSP estimator
(CLSP.jl) with signed inequality slacks.

A Julia port of rlppinv 3.0.0 (the methodology of pylppinv 5.0.0); see
[`lppinv`](@ref).
"""
module LPPinv

using LinearAlgebra
import CLSP
import CLSP: CLSPModel

export LPPinvError, lppinv

"""
    LPPinvError(message = "An error occurred in LPPinv"; code = nothing)

Exception type of the input errors of [`lppinv`](@ref) (pylppinv:
`LPPinvInputError`, rlppinv: `lppinvError`).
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

# a right-hand side as a vector
function _rhs(b, name)
    b isa Union{AbstractArray{<:Complex}, Complex} &&
        throw(LPPinvError("$name must be real, not complex."))
    b isa Real && !(b isa Bool) && return [Float64(b)]
    b isa AbstractMatrix && min(size(b)...) <= 1 && (b = vec(b))
    (b isa AbstractVector && all(v -> v isa Real, b)) ||
        throw(LPPinvError("$name must be a numeric vector."))
    Vector{Float64}(b)
end

# a matrix (a vector is one row)
function _rows(A, name)
    A isa Union{AbstractArray{<:Complex}, Complex} &&
        throw(LPPinvError("$name must be real, not complex."))
    A isa AbstractVector && (A = reshape(A, 1, :))
    (A isa AbstractMatrix && all(v -> v isa Real, A)) ||
        throw(LPPinvError("$name must be a numeric matrix."))
    Matrix{Float64}(A)
end

# bounds as n_vars (low, high) pairs: nothing = unbounded (a lower bound of
# 0 if non_negative); a NaN bound is passed to CLSP (a CLSPError)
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
    non_negative && any(p -> any(v -> v !== nothing && !isnan(v) && v < 0, p),
                        pairs) &&
        throw(LPPinvError("Negative lower or upper bounds are not allowed " *
                          "in linear programs."))
    [(p[1] === nothing ? lo0 : p[1], p[2]) for p in pairs]
end

"""
    lppinv(; c = nothing, A_ub = nothing, b_ub = nothing, A_eq = nothing,
           b_eq = nothing, non_negative = true, bounds = nothing,
           replace_value = NaN, tolerance = √eps, cond_tolerance = nothing,
           slack_sign = true, kwargs...)

# LPPinv Keywords
- `c` (*AbstractVector* of length *p*, optional): Objective function
  coefficients. Accepted for API parity with pylppinv (and
  `scipy.optimize.linprog`); not used by CLSP (the objective is not
  optimized).
- `A_ub` (*AbstractMatrix* of size *i* × *p*, optional): Matrix for
  inequality constraints `A_ub`·x ≤ `b_ub`. Each row receives a slack
  variable s\\_i (S\\_ii = +1). A vector is read as a single row.
- `b_ub` (*AbstractVector* of length *i*, optional): Right-hand side vector
  for inequality constraints. Rows with `Inf` impose no restriction and are
  dropped; `-Inf` raises an `LPPinvError` (no x satisfies `A_ub`[i, :]·x ≤
  −Inf); `NaN` raises a `CLSPError`.
- `A_eq` (*AbstractMatrix* of size *j* × *p*, optional): Matrix for equality
  constraints `A_eq`·x = `b_eq`. A vector is read as a single row.
- `b_eq` (*AbstractVector* of length *j*, optional): Right-hand side vector
  for equality constraints. ±`Inf` raises an `LPPinvError`; `NaN` raises a
  `CLSPError`.
- `non_negative` (*Bool*, default = `true`): If `true`, a missing lower
  bound is replaced by 0, and negative bounds raise an `LPPinvError`. If
  `false`, no default nonnegativity is applied.
- `bounds` (`nothing`, `(low, high)`, a vector of pairs, or a *p* × 2
  *matrix*, optional): Bounds on variables, passed to `CLSP.clsp` as
  `bounds` and enforced exactly in both steps (bounded-variable least
  squares in Step 1, constraints in Step 2). A single pair `(low, high)` is
  applied to all variables; a vector of pairs or a matrix gives one pair per
  variable (or a single pair). `nothing` denotes a missing side (a missing
  lower bound becomes 0 if `non_negative = true`, a missing upper bound is
  unbounded) and ±`Inf` an unbounded side; a `-Inf` lower bound (or any
  negative bound) requires `non_negative = false`; low = high fixes a
  variable; low ≤ high is required (a `NaN` bound is passed to CLSP.jl,
  which throws a `CLSPError`). If `nothing`, defaults to `(0, nothing)` for
  each variable (non-negativity) or, with `non_negative = false`, to no
  bounds.
- `replace_value` (*Real*, `NaN` or `nothing`, default = `NaN`): Final
  replacement value for any component of the returned x that violates the
  specified bounds by more than the given tolerance. Since the bounds are
  enforced exactly by CLSP, this is only a safeguard
  (`model.status["bound_error"]` reports the largest bound violation, 0 in
  practice). If `nothing`, no component is replaced.
- `tolerance` (*Real*, default = `sqrt(eps(Float64))`): Tolerance of CLSP
  (passed as `tolerance`: the bound and KKT tolerances of the bounded first
  step and the bound tolerance of the second-step verification, tol\\_v =
  sqrt(`tolerance`) · s\\_u, where s\\_u = ‖zhat‖\\_∞ (else ‖zhat0‖\\_∞) is the
  scale of the unknowns) and of the bounds in `replace_value`.
- `cond_tolerance` (*Real* or `nothing`, default = `nothing`):
  Singular-value cutoff for the custom condition number function. If
  `nothing`, the implementation uses an internal relative cutoff of `1e-14`.
- `slack_sign` (*Bool*, default = `true`): If `true`, the slacks of the
  inequality rows must be ≥ 0 (CLSP.jl's `slack_sign`), so that each row
  `A_ub`[i, :]·x ≤ `b_ub`[i] is free on its feasible side and a
  least-squares row on its infeasible side. If `false`, the slacks are free
  and the inequality rows impose no restriction (Example 3).

Please note that either `A_ub` and `b_ub` or `A_eq` and `b_eq` must be
provided.

**CLSP Keywords** (passed via `kwargs...` to `CLSP.clsp`; see the [CLSP.jl
README](https://github.com/econcz/CLSP.jl)):
`r` : *Integer*, default = `1`
Number of refinement iterations. Since LPPinv has no model rows (`M`), the
refinement has no effect (`model.r` = 1).
- `Z` (*AbstractMatrix* or `nothing`, default = `nothing`): A symmetric
  idempotent matrix (projector) on z = (x, s) for the Bott–Duffin inverse,
  of size (p + i) × (p + i) (after dropping the rows with `b_ub` = `Inf`).
  With bounds or signed slacks, `Z` must be diagonal (0/1), and the
  coordinates excluded by `Z` must admit 0.
- `rcond` (*Real* or *Bool*, default = `false`): Relative cutoff on the
  singular values of `A`·`Z`, which defines `A`\\_k (used in both steps).
  `false`: sqrt(max(size(`A`))·eps); `true`: `tolerance`; a number: the
  given cutoff. A discarded singular value is treated as an exact zero.
- `iteration_limit` (*Integer*, default = `50`): Maximum number of passes of
  the bounded first step, after which the Clarabel fallback is used.
- `final` (*Bool*, default = `true`): If `true`, the second step is solved:
  z minimizes a weighted L1/L2 norm around the unbounded first-step estimate
  `zhat0` subject to `A`\\_k`z` = w* and to the bounds and slack signs, where
  w* = `A`\\_k`zhat` is the fitted vector of the bounded least-squares problem
  of the first step. If `false`, `z` = `zhat`.
- `alpha` (*Real* or `nothing`, default = `nothing`): Regularization
  parameter (weight) in the final convex program, a single value in [0, 1]:
  - `α = 0`: Lasso (L1 norm)
  - `α = 1`: Tikhonov Regularization/Ridge (L2 norm)
  - `0 < α < 1`: Elastic Net, whose effect depends on the units of x (see
    the limitations of CLSP.jl)
  If `nothing`, α = 1: the solution is then unique and, for `Z` = I, the
  minimum-norm point (x, s) among the bounded least-squares solutions. A
  vector or tuple throws an `LPPinvError` (the selection by NRMSE was
  removed in pylppinv 5.0.0, since all α attain the same residual); `NaN`,
  `Inf`, non-numeric and out-of-range values throw a `CLSPError`.
- `scale` (*Bool*, default = `false`): If `true`, the columns of `A`·`Z` are
  equilibrated in both steps (the minimum-norm selection is then made in the
  scaled variables). Requires a diagonal (0/1) `Z`.
- `solver`, `solver_options...` (optional): Solver of the second step
  (*"OSQP"* or *"CLARABEL"*; default: Clarabel for α < 1, OSQP for α = 1
  with a Clarabel retry) and its attributes, e.g. `solver = "CLARABEL"` or
  `eps_abs = 1e-12`.

The keywords `problem`, `C`, `S`, `M` and `b` are set by LPPinv, which
builds the canonical form itself.

# Returns

The fitted CLSP model (*CLSPModel*; see the CLSP.jl README for all fields
and methods). Selected fields:
- `model.x` (*AbstractVector*): the *p* variables x.
- `model.y` (*AbstractVector*): the slacks s of the inequality rows (s =
  `b_ub` − `A_ub`·x up to the misfit of the rows; empty without `A_ub`).
- `model.z`, `model.zhat`, `model.zhat0` (*AbstractVector*): final solution
  z = (x, s), first-step (bounded least-squares) estimate, and unbounded
  first-step estimate `A`\\_k⁺`b` (the anchor of the second step).
- `model.A`, `model.b` (*AbstractMatrix*, *AbstractVector*): canonical
  matrix [`A_ub` | I; `A_eq` | 0] and right-hand side [`b_ub`; `b_eq`]
  (without the dropped rows).

`model.x_lb`, `model.x_ub`, `model.bounds`, `model.slack_sign`
bounds on x as applied (−`Inf`/`Inf` if unbounded), as passed to CLSP (one
pair per variable), and the sign restriction of the slacks.

`model.rho`, `model.residual`
smallest residual norm ‖`b` − w*‖₂ under the bounds (0 for feasible
constraints; `nothing` if `final` is `false`) and residual norm ‖`b` −
`A``z`‖₂ of the returned z.
- `model.status` (*Dict*): statuses of the last solve: `step1`, `rho`,
  `final`, `solver`, `retry`, `polish`, `tol_v`, `kkt_error`, `scale`,
  `bound_error`, `eq_error` (Example 5).

`model.fixed`, `model.fixed_at`, `model.rank`, `model.sv_discarded`
components of z at a bound at the end of the first step and the pass of
fixing, effective rank of `A`·`Z`, and discarded singular values.

`model.kappaC`, `model.kappaB`, `model.kappaA`
spectral κ() for the constraint rows, for *B* = `A`*C\\_canon*⁺ and for `A`
(without model rows, `A` consists of the constraint rows only).

`model.nrmse`, `model.z_lower`, `model.z_upper`, `model.x_lower`,
`model.x_upper`, `model.y_lower`, `model.y_upper`
NRMSE of the constraint rows and heuristic condition-weighted sensitivity
bands (`nrmse_partial` and `r2_partial` are `NaN` without model rows).

`summary()`, `corr()` (row-deletion diagnostics of the constraint rows) and
`ttest()` of CLSP.jl apply to the model. `cv_alpha()` is not informative for
LPPinv, since it holds out model rows, which LPPinv does not have; it
returns α = 1 with a warning.

# Errors

An `LPPinvError` (fields `message` and `code`; the counterpart of
`LPPinvInputError` in pylppinv and `lppinvError` in rlppinv) is thrown if no
complete constraint set (`A_ub`, `b_ub`) or (`A_eq`, `b_eq`) is given; if a
matrix and its right-hand side have different numbers of rows, or `A_ub` and
`A_eq` different numbers of columns; if the number of bounds is neither 1
nor the number of variables, or a bound is not a (low, high) pair; for
negative bounds with `non_negative = true`; for `b_ub` = `-Inf` or an
infinite `b_eq`; if no row with a finite right-hand side remains; for a
vector or tuple of α; and for complex or non-numeric data. Errors detected
by CLSP.jl (e.g. low > high or `NaN` in `b_ub`) are thrown as `CLSPError`.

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
| At least one complete constraint set (A\\_ub, b\\_ub) or (A\\_eq, b\\_eq) must be provided. | Neither pair is given, or a matrix without its right-hand side (or vice versa). |
| A\\_ub and b\\_ub must have the same number of rows: …. / A\\_eq and b\\_eq must have the same number of rows: …. | Non-conformable right-hand side. |
| A\\_ub and A\\_eq must have the same number of columns: …. | Different numbers of variables. |
| b\\_ub must not contain -Inf (no x satisfies A\\_ub @ x <= -Inf). / b\\_eq must not contain inf or -inf. | An impossible constraint; it is not dropped, since that would hide the infeasibility (the messages of pylppinv). |
| At least one constraint with a finite right-hand side must be provided. | All rows have `b_ub` = `Inf`. |
| Bounds length … does not match number of variables …. / Each bounds element must be a (low, high) pair. | Malformed `bounds`. |
| Negative lower or upper bounds are not allowed in linear programs. | A negative bound (including `-Inf`) with `non_negative = true`; use `non_negative = false`. |
| alpha must be a single value in [0, 1]; selection by NRMSE was removed in 5.0.0. | A vector or tuple of α (the version refers to pylppinv 5.0.0). |
| … must be true or false. / replace\\_value must be nothing, NaN or a number. | Invalid `non_negative`, `slack_sign` or `replace_value`. |
| A\\_eq must be real, not complex. / A\\_eq must be a numeric matrix. / b\\_eq must be a numeric vector. (likewise `A_ub`, `b_ub`) | Complex or non-numeric data. |

# Examples
```julia
using LPPinv
# x1 + x2 ≤ 4, x1 - x2 ≤ 1, x1 + 3 x2 ≤ 9, x ≥ 0
model = lppinv(A_ub = [1 1; 1 -1; 1 3], b_ub = [4, 1, 9])
model.x
```
"""
function lppinv(; c = nothing, A_ub = nothing, b_ub = nothing,
                A_eq = nothing, b_eq = nothing, non_negative = true,
                bounds = nothing, replace_value = NaN,
                tolerance = sqrt(eps(Float64)), cond_tolerance = nothing,
                slack_sign = true, kwargs...)
    # nothing: the default, also for the bound check of x
    tolerance === nothing && (tolerance = sqrt(eps(Float64)))
    for (name, v) in (("non_negative", non_negative),
                      ("slack_sign", slack_sign))
        (v isa Bool || (v isa Integer && v in (0, 1))) ||
            throw(LPPinvError("$name must be true or false."))
    end
    replace_value === nothing ||
        (replace_value isa Real && !(replace_value isa Bool)) ||
        throw(LPPinvError("replace_value must be nothing, NaN or a number."))
    # assert conformability of constraint sets (A_ub, b_ub) and (A_eq, b_eq)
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

    # (C), (S) Construct conformable blocks for the design matrix A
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

    # (result) Perform the estimation (rows with b_ub = Inf are dropped)
    finite_rows  = b .!= Inf
    any(finite_rows) ||
        throw(LPPinvError("At least one constraint with a finite " *
                          "right-hand side must be provided."))
    nonzero_cols = vec(sum(S[finite_rows, :] .!= 0; dims = 1)) .> 0
    kw     = Dict{Symbol, Any}(k => v for (k, v) in kwargs
                               if !(k in (:problem, :C, :S, :M, :b)))
    result = CLSP.clsp(; problem = "general", C = C[finite_rows, :],
                       S = S[finite_rows, nonzero_cols], b = b[finite_rows],
                       bounds = lohi, slack_sign = Bool(slack_sign),
                       tolerance = tolerance, cond_tolerance = cond_tolerance,
                       kw...)

    # (result) Replace out-of-bound values with replace_value
    if replace_value !== nothing
        out = (vec(result.x) .< result.x_lb .- tolerance) .|
              (vec(result.x) .> result.x_ub .+ tolerance)
        result.x[out] .= Float64(replace_value)
    end
    result
end

end # module LPPinv
