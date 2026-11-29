using LPPinv
using CLSP
using Logging
using Test

@testset "LPPinv.jl" begin

@testset "LP-type problems (pylppinv 5.0.0 references)" begin
    # x1 + x2 ≤ 4, x1 - x2 ≤ 1, x1 + 3 x2 ≤ 9, x ≥ 0
    m = lppinv(A_ub = [1 1; 1 -1; 1 3], b_ub = [4, 1, 9])
    @test m isa CLSPModel
    @test maximum(abs.(vec(m.x) .- [2.0, 2.0])) < 1e-9
    @test maximum(abs.(m.z .- [2.0, 2.0, 0.0, 1.0, 1.0])) < 1e-9
    @test all(m.y .>= -1e-12)                          # signed slacks
    # infeasible constraints: x1 + x2 ≤ 1 and x1 + x2 = 3, soft rows
    f = lppinv(A_ub = [1 1], b_ub = [1.0], A_eq = [1 1], b_eq = [3.0])
    @test maximum(abs.(vec(f.x) .- [1.0, 1.0])) < 1e-9
    @test abs(f.rho - sqrt(2)) < 1e-9
    # equality-only, free variables, rows with b_ub = Inf dropped
    e = lppinv(A_eq = [1 2 3], b_eq = [6.0], non_negative = false)
    @test abs(sum([1, 2, 3] .* vec(e.x)) - 6) < 1e-9
    i = lppinv(A_ub = [1 1; 1 0], b_ub = [2.0, Inf])
    @test size(i.A, 1) == 1
end

@testset "bounds, alpha and replace_value" begin
    m = lppinv(A_ub = [1 1 1], b_ub = [2.0], A_eq = [1 0 -1; 0 1 0],
               b_eq = [0.5, 2.5], bounds = (0, 2))
    @test all(-1e-9 .<= vec(m.x) .<= 2 + 1e-9)
    for a in (0.0, 0.5, 1.0)
        r = lppinv(A_ub = [1 1 1], b_ub = [2.0], A_eq = [1 0 -1],
                   b_eq = [0.5], alpha = a)
        @test r.status["final"] == "optimal" && r.alpha == a
    end
    n = lppinv(A_ub = [1 1], b_ub = [1.0], bounds = [(0, nothing),
                                                     (nothing, 0.2)])
    @test n.x_lb == [0.0, 0.0] && n.x_ub == [Inf, 0.2]
end

@testset "errors" begin
    @test_throws LPPinvError lppinv(A_ub = [1 1])
    @test_throws LPPinvError lppinv(A_ub = [1 1], b_ub = [1.0, 2.0])
    @test_throws LPPinvError lppinv(A_ub = [1 1], b_ub = [-Inf])
    @test_throws LPPinvError lppinv(A_eq = [1 1], b_eq = [Inf])
    @test_throws LPPinvError lppinv(A_ub = [1 1], b_ub = [1.0],
                                    A_eq = [1 1 1], b_eq = [1.0])
    @test_throws LPPinvError lppinv(A_ub = [1 1], b_ub = [1.0],
                                    bounds = (-1, 1))
    @test_throws LPPinvError lppinv(A_ub = [1 1], b_ub = [1.0],
                                    bounds = [(0, 1), (0, 1), (0, 1)])
    @test_throws LPPinvError lppinv(A_ub = [1 1], b_ub = [Inf])
    @test_throws LPPinvError lppinv(A_ub = [1 1], b_ub = [1.0],
                                    alpha = [0, 1])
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
