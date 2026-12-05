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

        # the projector on the circle of radius 0.05 around λ₂: ℓ₂(1) against the value of
        # data/spectral_coefficients_K256.txt (ordered Schur route, K = 256),
        # 0.4512057683733250347783247472920695716000747798253878350355161935199...
        d2 = certify_gkw_disc(sc, λ2, 0.05; eps_K = eps_K, B_norm = βK)
        pj = certify_gkw_projector(sc, d2)
        @test pj.ok
        ℓ2 = pj.row[1]
        ref = big"0.4512057683733250347783247472920695716000747798253878350355161935199"
        @test abs(real(BallArithmetic.mid(ℓ2)) - ref) <= BallArithmetic.rad(ℓ2)
        @test BallArithmetic.mid(pj.col[1]) == BallArithmetic.mid(pj.row[1])
        # the enclosure holds but is wide: e = r M M0 max(γ1, γ2) with γ1 = ‖G12‖ not small for a
        # frame invariant on the right only (see the docstring of GKWProjectorCertificate)
        @test pj.e > 1e-3
    end
end
