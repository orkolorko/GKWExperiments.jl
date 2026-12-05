using Test
using GKWExperiments
using ArbNumerics
using BallArithmetic
using CertifiedPseudospectra
using LinearAlgebra
using GenericLinearAlgebra

# The reverse Ritz stages at a small size: K = 48, 256 bits, a 10-dimensional frame.
@testset "GaussSpectrum stages" begin
    setprecision(ArbFloat, 256)
    setprecision(BigFloat, 256) do
        K = 48
        Ab = assemble_gkw_ball(K)
        A64 = Float64.(real.(BallArithmetic.mid(Ab)))
        n = K + 1
        Q0, _ = two_sided_frame(x -> A64 * x, x -> A64' * x, n, 1e-6; ks = 4, droptol = 1e-14)
        Q = refine_frame(Ab, Q0; steps = 40)
        gbar, abar = far_block_bound(Ab, Q)
        @test 0 < gbar < 1e-6 && abar >= 1
        sc = certify_split(LinOp(Ab), Q; far_bound = (gbar, abar))
        eps_K = GKWExperiments._arb_to_float64_upper(compute_Δ(K; N = 1000))
        βK = GKWExperiments._arb_to_float64_upper(compute_beta_K(K; N = 1000))
        @test βK < GKWExperiments._arb_to_float64_upper(compute_C2(1000))

        # the subdominant eigenvalue, λ₂ = −0.3036630028987326586974481219015562331108...
        λ2 = -0.30366300289873266
        dc = certify_gkw_disc(sc, λ2, 1e-3; eps_K = eps_K, B_norm = βK)
        @test dc.count_ok && dc.count_AK == 1
        @test dc.bridge_ok && dc.alpha < 1
        @test dc.resolvent_LK >= dc.resolvent_AK
        # a disc with no eigenvalue of A_K
        d0 = certify_gkw_disc(sc, 0.5, 0.05; eps_K = eps_K, B_norm = βK)
        @test d0.count_ok && d0.count_AK == 0 && d0.bridge_ok
    end
end
