# Regression and acceptance tests for LPPinv.jl 1.0.0 (a port of
# tests/testthat of rlppinv 3.1.0, itself a port of tests/test_lppinv.py of
# pylppinv 5.1.0; the random problems and their scipy/CLARABEL references
# are read from fixtures.jl)
using LPPinv
using CLSPModels
using Dates
using LinearAlgebra: I, norm
using Logging
using Test

include("fixtures.jl")

const TOL  = 1e-8                                      # numerical tolerance
const A_UB = [1.0  1.0;                                # small LP
              1.0 -1.0]
const B_UB = [4.0, 1.0]
const A_EQ = [1.0 2.0]
const B_EQ = [5.0]

_close(a, b, tol = TOL) = all(abs.(vec(a) .- vec(b)) .<= tol)

# [A_ub | I; A_eq | 0] and [b_ub; b_eq]
function _canonical(A_ub, b_ub, A_eq, b_eq)
    n_ub = size(A_ub, 1)
    A    = [A_ub Matrix(1.0I, n_ub, n_ub); A_eq zeros(size(A_eq, 1), n_ub)]
    (A = A, b = vcat(b_ub, b_eq))
end

# small LP, x ≥ 0
_lp(; kw...) = lppinv(; A_ub = A_UB, b_ub = B_UB, A_eq = A_EQ, b_eq = B_EQ,
                      kw...)
# fit a fixture case
_fit(cs; kw...) = lppinv(; A_ub = cs.A_ub, b_ub = cs.b_ub, A_eq = cs.A_eq,
                         b_eq = cs.b_eq, kw...)
# the message of an exception of type T thrown by f
function _message(f, T)
    try
        f()
    catch e
        e isa T && return sprint(showerror, e)
        rethrow()
    end
    "no exception"
end
_throws(f, T, pattern) = occursin(pattern, _message(f, T))
# no log record at level Warn or above
_silent(f) = (@test_logs min_level = Logging.Warn f(); true)

@testset "LPPinv.jl" begin

# 0. Package under test
@testset "the package and its dependency have the expected versions" begin
    @test pkgversion(LPPinv) == v"1.0.0"
    @test pkgversion(CLSPModels) >= v"1.0.0"
end

# 1. Canonical form: C = [A_ub; A_eq], S = [I; 0], bounds, slack_sign
@testset "the canonical form is [A_ub | I; A_eq | 0]" begin
    fit = _lp()
    cf  = _canonical(A_UB, B_UB, A_EQ, B_EQ)
    @test fit.A == cf.A && fit.b == cf.b
    @test fit.C_idx == (3, 2)
    @test fit.S_idx == (3, 4)                          # 1-based columns
    @test fit.x_lb == [0.0, 0.0] && all(isinf, fit.x_ub)
    @test fit.slack_sign === true
    @test size(fit.x) == (2, 1) && length(fit.y) == 2
    @test fit isa CLSPModel
end

@testset "an equality-only problem has no slacks" begin
    fit = lppinv(A_eq = A_EQ, b_eq = B_EQ)
    @test size(fit.A) == (1, 2)
    @test isempty(fit.y)
    @test fit.S_idx == (3, 2)                          # empty (last < first)
end

# 2. Feasible LP-type problem with x ≥ 0 and ≤ rows
@testset "a feasible LP returns the minimum-norm feasible point" begin
    for cs in LP_FEASIBLE
        fit = _fit(cs)
        x   = vec(fit.x)
        @test fit.status["step1"] == "converged"
        @test fit.status["final"] in ("optimal", "optimal_inaccurate")
        @test fit.rho < TOL && fit.residual < 1e-6
        @test all(cs.A_ub * x .<= cs.b_ub .+ 1e-6)
        @test _close(cs.A_eq * x, cs.b_eq, 1e-6)
        @test all(x .>= -TOL) && all(fit.y .>= -TOL)
        @test _close(fit.z, cs.z_ref, 1e-5)            # CLARABEL reference
    end
end

@testset "the objective c is not used" begin
    z0 = _lp().z
    for obj in ([1.0, 1.0], [-1.0, -2.0], [5.0, -3.0])
        @test _lp(c = obj).z == z0
    end
end

# 3. Infeasible or inconsistent constraints: soft rows
@testset "infeasible constraints are traded off in least squares" begin
    fit = lppinv(A_ub = [1.0 1.0], b_ub = [1.0],       # x1 + x2 ≤ 1
                 A_eq = [1.0 1.0], b_eq = [3.0])       # x1 + x2 = 3
    @test fit.status["step1"] == "converged"
    @test abs(fit.rho - sqrt(2)) < TOL                 # rows traded off
    @test abs(fit.residual - fit.rho) < 1e-6
    @test abs(sum(fit.x) - 2) < 1e-6
    @test abs(fit.y[1]) < 1e-6
    @test all(fit.x .>= -TOL)
    @test _close(fit.x, [1.0, 1.0], 1e-9)
end

@testset "rho of infeasible LPs is the scipy BVLS residual" begin
    for cs in LP_INFEASIBLE
        fit = _fit(cs)
        rho = cs.rho_ref
        @test rho > 1e-3
        @test abs(fit.rho - rho) < 1e-8 * max(1, rho)
        @test abs(fit.residual - fit.rho) < 1e-6 * max(1, rho)
        @test fit.status["bound_error"] <= TOL
        @test fit.status["eq_error"] <= fit.status["tol_v"]
    end
end

# 4. Equality-only problem
@testset "an unbounded equality-only problem gives the pseudoinverse" begin
    cs  = EQ_ONLY[1]
    fit = lppinv(A_eq = cs.A, b_eq = cs.b, non_negative = false)
    @test _close(fit.x, cs.x_ref)
    @test fit.rho < TOL
    @test fit.status["rho"] == "pinv"
    # x · (1, 2, 3) = 6 with free variables
    e = lppinv(A_eq = [1 2 3], b_eq = [6.0], non_negative = false)
    @test abs(sum([1, 2, 3] .* vec(e.x)) - 6) < 1e-9
end

@testset "a non-negative equality-only problem is feasible" begin
    cs  = EQ_ONLY[2]
    fit = lppinv(A_eq = cs.A, b_eq = cs.b)
    @test all(fit.x .>= -TOL) && fit.rho < TOL
    @test _close(fit.x, cs.x_ref, 1e-5)                # CLARABEL reference
end

# 5. Bounds and slack signs
@testset "bounds and slack signs are satisfied exactly" begin
    for cs in LP_BOUNDS
        fit = _fit(cs; non_negative = false,
                   bounds = collect(zip(cs.lo, cs.hi)))
        x   = vec(fit.x)
        @test all(x .>= cs.lo .- TOL) && all(x .<= cs.hi .+ TOL)
        @test all(fit.y .>= -TOL) && !any(isnan, x)
        @test fit.status["step1"] in ("converged", "bvls fallback")
    end
end

@testset "the forms of bounds are equivalent" begin
    ref = _lp(bounds = [(0, 3), (0, 3)]).z
    for bounds in ((0, 3), [0, 3], [(0, 3)], [0 3; 0 3], [0 3],
                   [(nothing, 3), (nothing, 3)], [(nothing, 3)],
                   [[0, 3], [0, 3]])
        @test _lp(bounds = bounds).z == ref
    end
    fit = _lp(bounds = [(nothing, 3), (1, nothing)])   # nothing lower: 0
    @test fit.x_lb == [0.0, 1.0]
    @test fit.x_ub[1] == 3 && isinf(fit.x_ub[2])
    fit = _lp(bounds = (nothing, nothing), non_negative = false)
    @test all(isinf, fit.x_lb) && all(isinf, fit.x_ub)
    fit = _lp(bounds = (-Inf, Inf), non_negative = false)
    @test all(isinf, fit.x_lb) && all(isinf, fit.x_ub)
    n = lppinv(A_ub = [1 1], b_ub = [1.0],
               bounds = [(0, nothing), (nothing, 0.2)])
    @test n.x_lb == [0.0, 0.0] && n.x_ub == [Inf, 0.2]
    @test _throws(() -> _lp(bounds = fill((0, 1), 3)), LPPinvError,
                  "Bounds length")
    @test _throws(() -> _lp(bounds = (-1, 1)), LPPinvError, "Negative")
    @test _throws(() -> _lp(bounds = (-Inf, 1)), LPPinvError, "Negative")
    @test _throws(() -> _lp(bounds = (2, 1)), CLSPError, "lo ≤ hi")
    @test _throws(() -> _lp(bounds = (NaN, 1)), CLSPError, "lo ≤ hi")
    @test _throws(() -> _lp(bounds = [(0, 1, 2), (0, 1)]), LPPinvError,
                  "pair")
    @test _throws(() -> _lp(bounds = zeros(2, 3)), LPPinvError, "pair")
    @test _throws(() -> _lp(bounds = "0"), LPPinvError, "pair")
    @test _throws(() -> _lp(bounds = (true, 1)), LPPinvError, "pair")
end

@testset "empty bounds cannot disable default non-negativity" begin
    for non_negative in (true, false),
        bounds in ((), Float64[], Any[], zeros(0, 2))
        @test_throws LPPinvError lppinv(A_eq = [1.0;;], b_eq = [-1.0],
                                        bounds = bounds,
                                        non_negative = non_negative)
    end
    @test _close(lppinv(A_eq = [1.0;;], b_eq = [-1.0]).x, [0.0], TOL)
    @test _close(lppinv(A_eq = [1.0;;], b_eq = [-1.0],
                        non_negative = false).x, [-1.0], TOL)
end

@testset "a fixed variable is returned exactly and nothing is replaced" begin
    fit = _lp(bounds = [(1, 1), (0, nothing)])         # x1 = 1
    @test fit.x[1, 1] === 1.0
    @test fit.fixed[1]
    @test !any(isnan, fit.x)                           # nothing replaced
end

@testset "slack_sign = false leaves the slacks free" begin
    fit = lppinv(A_ub = [1.0 1.0], b_ub = [1.0], A_eq = [1.0 1.0],
                 b_eq = [3.0], slack_sign = false)
    @test fit.slack_sign === false
    @test fit.y[1] < -1                                # ≤ row absorbed
    @test fit.rho < TOL && abs(sum(fit.x) - 3) < 1e-6
end

# 6. alpha: a single value in [0, 1]
@testset "alpha must be a single value in [0, 1]" begin
    for alpha in ([0, 1], [0.5], (0, 1), (0.5,))
        @test _throws(() -> _lp(alpha = alpha), LPPinvError, "single value")
    end
    for alpha in (2, -0.1, NaN, missing, Inf, "1")
        @test _throws(() -> _lp(alpha = alpha), CLSPError, "single value")
    end
    cs   = LP_ALPHA[1]
    fits = [[_fit(cs; alpha = a) for a in (0.0, 0.5, 1.0)];
            _fit(cs; alpha = nothing)]
    for fit in fits
        @test abs(fit.residual - fits[3].residual) < 1e-5
    end
    @test fits[4].alpha == 1
    @test fits[4].z == fits[3].z
    for a in (0.0, 0.5, 1.0)
        r = lppinv(A_ub = [1 1 1], b_ub = [2.0], A_eq = [1 0 -1],
                   b_eq = [0.5], alpha = a)
        @test r.status["final"] == "optimal" && r.alpha == a
    end
end

# 7. Step 1 against scipy BVLS on the same canonical system
@testset "the bounded first step matches scipy BVLS" begin
    for cs in LP_STEP1
        fit  = _fit(cs; bounds = [(0, h) for h in cs.hi], final = false)
        cf   = _canonical(cs.A_ub, cs.b_ub, cs.A_eq, cs.b_eq)
        zhat = fit.zhat
        lb   = zeros(11)
        ub   = [cs.hi; fill(Inf, 5)]
        @test fit.status["step1"] == "converged"
        @test abs(norm(cf.b .- cf.A * zhat) - cs.rho_ref) < 1e-8
        @test _close(cf.A * zhat, cs.Az_ref, 1e-6)     # unique fit
        @test all(zhat .>= lb .- TOL) && all(zhat .<= ub .+ TOL)
    end
end

# 8. Options passed through to CLSP
@testset "the options are passed through to clsp()" begin
    fit = _lp(final = false)
    @test fit.final === false
    @test fit.status["final"] == "skipped"
    @test fit.z == fit.zhat
    fit = _lp(scale = true, rcond = 1e-10, iteration_limit = 7,
              tolerance = 1e-10, cond_tolerance = 1e-12, r = 2)
    @test fit.scale && fit.status["scale"] === true
    @test fit.rcond === 1e-10
    @test fit.iteration_limit === 7
    @test fit.tolerance === 1e-10
    @test fit.cond_tolerance === 1e-12
    @test fit.r_max === 2
    fit = _lp(solver = "CLARABEL", bounds = (0, 1))
    @test fit.status["solver"] == "CLARABEL"
    fit = _lp(alpha = 0, bounds = (0, 1))              # as in pylppinv 5.1.0
    @test fit.status["solver"] == "CLARABEL"
    @test fit.alpha == 0
    fit = _lp(C = Matrix(1.0I, 2, 2), S = nothing, M = Matrix(1.0I, 2, 2),
              b = [1.0, 2.0], problem = "ap")
    @test fit.z == _lp().z                             # ignored
    @test_throws MethodError lppinv(nothing, A_UB, B_UB)  # keywords only
end

# 9. Rows with an infinite right-hand side and input errors
@testset "rows with b_ub = Inf are dropped" begin
    fit  = _lp(b_ub = [Inf, 1.0])
    fit1 = lppinv(A_ub = A_UB[2:2, :], b_ub = B_UB[2:2], A_eq = A_EQ,
                  b_eq = B_EQ)
    @test size(fit.A) == (2, 3)
    @test fit.z == fit1.z
    @test _throws(() -> lppinv(A_ub = A_UB, b_ub = [Inf, Inf]), LPPinvError,
                  "finite")
    @test _throws(() -> _lp(b_ub = [NaN, 1.0]), CLSPError, "finite")
    i = lppinv(A_ub = [1 1; 1 0], b_ub = [2.0, Inf])
    @test size(i.A, 1) == 1
end

@testset "b_ub = -Inf and an infinite b_eq are rejected" begin
    # x ≤ -Inf and A_eq·x = ±Inf are not vacuous: an input error
    @test _throws(() -> lppinv(A_ub = [1.0;;], b_ub = [-Inf],
                               A_eq = [1.0;;], b_eq = [1.0]),
                  LPPinvError, "-Inf")
    for v in (Inf, -Inf)
        @test _throws(() -> lppinv(A_ub = [1.0;;], b_ub = [0.5],
                                   A_eq = [1.0;;], b_eq = [v]),
                      LPPinvError, "inf")
    end
    @test _throws(() -> lppinv(A_ub = [1.0;;], b_ub = [0.5], A_eq = [1.0;;],
                               b_eq = [NaN]), CLSPError, "finite")
    fit = lppinv(A_ub = [1.0;;], b_ub = [Inf], A_eq = [1.0;;], b_eq = [1.0])
    @test _close(fit.x, [1.0], 1e-10)
    @test size(fit.A) == (1, 1)
end

@testset "malformed inputs throw an LPPinvError" begin
    @test _throws(() -> lppinv(c = [1.0, 1.0]), LPPinvError, "complete")
    @test _throws(() -> lppinv(A_ub = A_UB), LPPinvError, "complete")
    @test _throws(() -> lppinv(b_eq = B_EQ), LPPinvError, "complete")
    @test _throws(() -> lppinv(A_eq = A_EQ, b_eq = [1.0, 2.0]), LPPinvError,
                  "same number of rows")
    @test _throws(() -> lppinv(A_ub = A_UB, b_ub = [1.0]), LPPinvError,
                  "same number of rows")
    @test _throws(() -> _lp(A_eq = [1.0 1.0 1.0]), LPPinvError,
                  "same number of columns")
    err = try lppinv(A_ub = A_UB) catch e; e end
    @test err isa LPPinvError && err.code === nothing
    @test sprint(showerror, LPPinvError("m"; code = 7)) ==
          "LPPinvError: m [Code: 7]"
end

@testset "a number beyond the Float64 range is an unbounded side" begin
    # rlppinv 3.1.0 reads 1e400 as Inf, i.e. an unbounded side (pylppinv
    # 5.1.0 rejects 10**400); Julia does not parse the literal 1e400, and a
    # BigInt or BigFloat beyond the Float64 range becomes ±Inf, as in R
    big_ = big(10)^400
    @test Float64(big_) == Inf && Float64(-big"1e400") == -Inf
    ref = lppinv(A_eq = [1.0;;], b_eq = [1.0], bounds = (0, Inf))
    for bounds in ((0, big_), [(0, big_)], [0 big_], [0, big_],
                   (0, big"1e400"), [(nothing, big_)])
        fit = lppinv(A_eq = [1.0;;], b_eq = [1.0], bounds = bounds)
        @test fit.x_ub == [Inf]
        @test fit.x == ref.x
        @test _close(fit.x, [1.0])
    end
    # -Inf with x ≥ 0: a negative bound (R: bounds = c(-1e400, 1))
    @test _throws(() -> lppinv(A_eq = [1.0;;], b_eq = [1.0],
                               bounds = (-big_, 1)),
                  LPPinvError, "Negative")
    fit = lppinv(A_eq = [1.0;;], b_eq = [-1.0], bounds = (-big_, big_),
                 non_negative = false)
    @test fit.x_lb == [-Inf] && fit.x_ub == [Inf]
    @test _close(fit.x, [-1.0])
    # lo = Inf or hi = -Inf admits no value (R: a clspError)
    for bounds in ((big_, nothing), (0, -big_))
        @test _throws(() -> lppinv(A_eq = [1.0;;], b_eq = [1.0],
                                   bounds = bounds, non_negative = false),
                      CLSPError, "lo ≤ hi")
    end
    # representable big numbers keep their values
    fit = lppinv(A_eq = [1.0;;], b_eq = [1.0], bounds = (big(0), big(2)^100))
    @test fit.x_ub == [2.0^100] && fit.x == ref.x
    # replace_value beyond the Float64 range is ±Inf (R: 1e400), a number
    for v in (big_, -big_)
        fit = lppinv(A_eq = [1.0;;], b_eq = [1.0], replace_value = v)
        @test fit.x == ref.x                           # nothing replaced
        bad = deepcopy(fit)
        bad.x[1, 1] = -1.0                             # a violated bound
        @test LPPinv._replace_x!(bad, v, sqrt(eps())).x[1, 1] ===
              Float64(v)
    end
end

@testset "vectors are read as rows" begin
    fit = lppinv(A_ub = [1, 1], b_ub = 4, A_eq = [1, 2], b_eq = 5)
    ref = lppinv(A_ub = [1.0 1.0], b_ub = [4.0], A_eq = A_EQ, b_eq = B_EQ)
    @test size(fit.A) == (2, 3)
    @test fit.z == ref.z
    fit = lppinv(A_eq = [1 0; 0 1], b_eq = [1 2])      # a 1 × 2 matrix
    @test _close(fit.x, [1.0, 2.0])
end

@testset "replace_value is applied to cells outside the bounds" begin
    fit0 = _lp()
    @test !any(isnan, fit0.x)                          # bounds hold exactly
    bad  = deepcopy(fit0)
    bad.x[1, 1] = -1.0                                 # a violated bound
    fit  = LPPinv._replace_x!(deepcopy(bad), -99, sqrt(eps()))
    @test fit.x[1, 1] === -99.0
    @test fit.x[2, 1] == fit0.x[2, 1]
    @test fit.z == fit0.z                              # x only
    @test isnan(LPPinv._replace_x!(deepcopy(bad), NaN, sqrt(eps())).x[1, 1])
    keep = LPPinv._replace_x!(deepcopy(bad), nothing, sqrt(eps()))
    @test keep.x[1, 1] === -1.0                        # nothing: kept
    @test keep.x[2:end, 1] == fit0.x[2:end, 1]
    near = deepcopy(fit0)
    near.x[1, 1] = -1e-9                               # within tolerance
    @test LPPinv._replace_x!(near, -99, sqrt(eps())).x[1, 1] == -1e-9
end

@testset "regular problems issue no warnings" begin
    for k in 1:3
        cs = k != 2 ? LP_FEASIBLE[k] : LP_INFEASIBLE[k]
        @test _silent(() -> _fit(cs))
    end
end

@testset "rescaling a homogeneous system leaves the estimate unchanged" begin
    # s x1 - s x2 = 0, 1 ≤ x1 ≤ 2, 0 ≤ x2 ≤ 2: x = (1, 1) for every α and
    # s ≠ 0
    for s in (1.0, 1e-8, 1e-10, 1e-14), a in (0.0, 0.5, 1.0)
        local fit
        @test _silent(() -> (fit = lppinv(A_eq = [s -s], b_eq = [0.0],
                                          bounds = [(1, 2), (0, 2)],
                                          alpha = a)))
        @test _close(fit.x, [1.0, 1.0], 1e-6)
    end
end

@testset "malformed options throw an LPPinvError" begin
    A = [1.0 1.0]
    @test _throws(() -> lppinv(A_eq = A, b_eq = [1.0], replace_value = "bad"),
                  LPPinvError, "replace_value must be nothing, NaN or a")
    @test _throws(() -> lppinv(A_eq = A, b_eq = [1.0], replace_value = true),
                  LPPinvError, "replace_value")
    @test _throws(() -> lppinv(A_eq = A, b_eq = [1.0],
                               non_negative = [true, false]),
                  LPPinvError, "non_negative must be true or false")
    @test _throws(() -> lppinv(A_eq = A, b_eq = [1.0], slack_sign = missing),
                  LPPinvError, "slack_sign must be true or false")
    @test _throws(() -> lppinv(A_eq = A, b_eq = [1.0], slack_sign = 2),
                  LPPinvError, "slack_sign must be true or false")
    @test all(isfinite, lppinv(A_eq = A, b_eq = [1.0],
                               replace_value = NaN).x)
    # complex and non-numeric data
    @test _throws(() -> lppinv(A_eq = [1im 1], b_eq = [1.0]), LPPinvError,
                  "A_eq must be real, not complex")
    @test _throws(() -> lppinv(A_eq = [1.0 0.0; 0.0 1.0], b_eq = [1, 2im]),
                  LPPinvError, "b_eq must be real, not complex")
    @test _throws(() -> lppinv(A_eq = [1.0 0.0; 0.0 1.0],
                               b_eq = Any[1, [2, 3]]),
                  LPPinvError, "b_eq must be a numeric vector")
    @test _close(lppinv(A_eq = [1.0 0.0; 0.0 1.0], b_eq = Any[1, 2]).x,
                 [1.0, 2.0])
    for v in (sin, Dict(1 => 2), "1", [[1, 2], [3, 4]])
        @test _throws(() -> lppinv(A_eq = v, b_eq = [1.0, 2.0]),
                      LPPinvError, "A_eq must be a numeric matrix")
        @test _throws(() -> lppinv(A_ub = v, b_ub = [1.0, 2.0]),
                      LPPinvError, "A_ub must be a numeric matrix")
    end
    for v in (sin, Dict(1 => 2), "1", [missing, 1.0])
        @test _throws(() -> lppinv(A_eq = [1.0 0.0; 0.0 1.0], b_eq = v),
                      LPPinvError, "b_eq must be a numeric vector")
        @test _throws(() -> lppinv(A_ub = [1.0 0.0; 0.0 1.0], b_ub = v),
                      LPPinvError, "b_ub must be a numeric vector")
    end
    # dates are not numbers
    d = [Date(2026, 1, 1), Date(2026, 1, 2)]
    @test _throws(() -> lppinv(A_eq = [1.0 0.0; 0.0 1.0], b_eq = d),
                  LPPinvError, "b_eq must be a numeric vector")
    @test _throws(() -> lppinv(A_eq = permutedims(d), b_eq = [1.0]),
                  LPPinvError, "A_eq must be a numeric matrix")
end

@testset "iteration_limit, tolerance, solver and large units" begin
    fit = lppinv(A_eq = [1.0 0.0; 0.0 1.0], b_eq = [1.0, 2.0],
                 iteration_limit = 1e300)
    @test maximum(abs.(vec(fit.x) .- [1, 2])) < 1e-8  # as pylppinv
    fit = lppinv(A_eq = [1.0 0.0; 0.0 1.0], b_eq = [1.0, 2.0],
                 tolerance = nothing)                  # the default
    @test maximum(abs.(vec(fit.x) .- [1, 2])) < 1e-8
    @test fit.tolerance == sqrt(eps(Float64))
    @test _throws(() -> lppinv(A_eq = [1.0 0.0; 0.0 1.0], b_eq = [1.0, 2.0],
                               solver = ["OSQP", "CLARABEL"]),
                  CLSPError, "solver must be nothing or the name of a solver")
    # constraints in large units (s = 1e9) returned (-0.3, -0.3, 0.9)
    # through earlier versions of CLSP instead of (-0.3, -0.3, -0.3)
    A = [2.0 2.0 1.0; -1.0 -1.0 0.0]
    for s in (1.0, 1e9, 1e12)
        local fit
        @test _silent(() -> (fit = lppinv(A_eq = s .* A,
                                          b_eq = s .* [-3.0, 2.0],
                                          bounds = (-0.3, 0.9),
                                          non_negative = false)))
        @test maximum(abs.(vec(fit.x) .+ 0.3)) < 1e-12
    end
end

@testset "bounded Ridge and the polish of Step 2 for every alpha" begin
    m = lppinv(A_eq = [1.0 2.0], b_eq = [5.0],
               bounds = [(0, 0.5), (0, Inf)], alpha = 1)
    @test m.status["final"] == "optimal"
    @test isapprox(vec(m.x), [0.5, 2.25]; rtol = 1e-8)
    # CLSPModels.jl 1.0.0: status["polish"] is reported for every α (an exact
    # polish with a diagonal Z)
    for a in (0.0, 0.5, 1.0)
        m = lppinv(A_eq = [1.0 2.0], b_eq = [5.0],
                   bounds = [(0, 0.5), (0, Inf)], alpha = a)
        @test m.status["polish"] === true
        @test m.status["solver"] == (a == 1 ? "OSQP" : "CLARABEL")
        @test isapprox(vec(m.x), [0.5, 2.25]; rtol = 1e-12)
    end
end

@testset "rows that differ in scale by more than 1e12 are reported" begin
    # CLSPModels.jl 1.0.0: a warning for the rows of a connected block of A that
    # differ in scale by more than 1e12; the fit is still returned
    local m
    @test_logs (:warn, r"differ in scale") match_mode = :any begin
        m = lppinv(A_eq = [1e13 1e13; 0.0 1.0; 1.0 0.0],
                   b_eq = [2e13, 1.0, 1.0], non_negative = false)
    end
    @test _close(m.x, [1.0, 1.0], 1e-9)
    @test m.status["final"] == "optimal"
end

@testset "a genuine small singular value of the free set" begin
    # the exact binary witness [2^27, 1 - 2^27, 0] solves A·x = b
    A = [1.0 1.0 0.0; 2.0^-27 0.0 1.0]
    for a in (0.0, 0.5, 1.0)
        m = with_logger(NullLogger()) do
            lppinv(A_eq = A, b_eq = [1.0, 1.0], non_negative = false,
                   bounds = [(nothing, nothing), (nothing, nothing),
                             (0.0, 0.0)], alpha = a)
        end
        @test sqrt(sum(abs2, A * vec(m.x) .- 1.0)) <= 1e-6
    end
    # a genuine direction under large fixed offsets
    d = 2.0^-27; H = 2.0^44; v = d * H / 2
    A7 = [1.0 1.0 1.0 0.0; 0.0 d 0.0 1.0]
    m = with_logger(NullLogger()) do
        lppinv(A_eq = A7, b_eq = [0.0, 1.0], non_negative = false,
               bounds = [(nothing, nothing), (nothing, nothing), (-H, -H),
                         (-v, -v)], final = false)
    end
    @test sqrt(sum(abs2, A7 * vec(m.x) .- [0.0, 1.0])) <= 1e-6
    # Step 1 in tiny units
    u  = 1e-12
    A8 = u .* [1.0 1.0 0.0; 1e-9 0.0 1.0]
    m = with_logger(NullLogger()) do
        lppinv(A_eq = A8, b_eq = u .* [1.0, 1.0], non_negative = false,
               bounds = [(nothing, nothing), (nothing, nothing), (0.0, 0.0)],
               final = false)
    end
    @test sqrt(sum(abs2, A8 * m.zhat[1:3] .- u)) / u <= 1e-6
end

end
