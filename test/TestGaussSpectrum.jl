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

        # the circle of radius 0.05 around λ₂, for the projector below; ℓ₂(1) of
        # data/spectral_coefficients_K256.txt (ordered Schur route, K = 256) is `ref`
        d2 = certify_gkw_disc(sc, λ2, 0.05; eps_K = eps_K, B_norm = βK)
        ref = big"0.4512057683733250347783247472920695716000747798253878350355161935199"

        # the same coefficient from one Schur pair of A_K (no reordering), with M_A from the
        # reduction's disc and the bridge term at K
        F = schur(Complex{BigFloat}.(BallArithmetic.mid(Ab)))
        δ, ε = schur_pair_defects(Ab, F.Z, F.T)
        p = argmin(abs.(diag(F.T) .- λ2))
        θ, _ = GKWExperiments.projector_approximation_error_rigorous(2π * 0.05 * (1 + 4eps()),
            d2.resolvent_LK, eps_K)
        sc2 = spectral_coefficient(F.Z, F.T, p; δ = δ, ε = ε, M_A = d2.resolvent_AK, r = 0.05,
            theta = θ)
        # e₀*P₂e₀ = ℓ₂(1)·v₂(0) does not depend on how v₂ is normalised; the deposit
        # (doi:10.7910/DVN/HKM3Y2, K = 1024) has ℓ₂(1) = 0.45120576837332503477832… with the
        # unit eigenvector of v₂(0) = 0.5705092065900893148312340912…
        ℓ = sc2.ell1
        prod_ref = ref * big"0.5705092065900893148312340912"
        @test abs(real(BallArithmetic.mid(ℓ)) - prod_ref) <= BallArithmetic.rad(ℓ) + 1e-25
        @test BallArithmetic.rad(ℓ) < 1e-4          # the bridge term at K = 48 (ε_48 ≈ 2e-8)
        @test BallArithmetic.mid(sc2.row[1]) == BallArithmetic.mid(sc2.col[1])
        # the convention ‖v₂‖ = 1, v₂(1) > 0: the deposit's v₂(0) is positive, so its ℓ₂(1) applies
        ℓ1n, v, duals = normalized_eigenpair(sc2)
        @test abs(BallArithmetic.mid(ℓ1n) - ref) <= BallArithmetic.rad(ℓ1n) + 1e-25
        @test abs(BallArithmetic.mid(v[1]) - big"0.5705092065900893148312340912") <= BallArithmetic.rad(v[1]) + 1e-25
        @test abs(BallArithmetic.mid(duals[1]) - BallArithmetic.mid(ℓ1n)) <= BallArithmetic.rad(duals[1]) + BallArithmetic.rad(ℓ1n)

        # the residual lemma with the same eigenvectors, x̂ = Q x_T, ŵ = Q conj(w_T), and the
        # resolvent of L on the circle from the reduction
        xT, wT = triangular_eigvec_balls(F.T, p)
        x̂ = F.Z * BallArithmetic.mid.(xT)
        ŵ = F.Z * conj.(BallArithmetic.mid.(wT))
        rp = residual_projector(Ab, x̂, ŵ, F.T[p, p]; eps_K = eps_K, beta_K = βK, M = d2.resolvent_L)
        @test rp.ok
        e00 = rp.x[1] * conj(rp.w[1])                # e₀* x̂ŵ* e₀
        @test abs(real(BallArithmetic.mid(e00)) - prod_ref) <= rp.proj_err + BallArithmetic.rad(e00) + 1e-25
        @test abs(F.T[p, p] - λ2) <= rp.lambda_err + 1e-16
        @test rp.lambda_err < 1e-7                 # first order in ε_48 ≈ 2.4e-8 (one-sided truncation)

        # GaussKuzmin: ∫_0^x of 1 and of (t − 1), in balls
        one_b(c) = Ball(Complex{BigFloat}(c), zero(BigFloat))
        x = big"0.375"
        I0 = GKWExperiments.GaussKuzmin._integral([one_b(1)], x)
        I1 = GKWExperiments.GaussKuzmin._integral([one_b(0), one_b(1)], x)
        @test abs(BallArithmetic.mid(I0) - x) <= BallArithmetic.rad(I0)
        @test abs(BallArithmetic.mid(I1) - ((x - 1)^2 - 1) / 2) <= BallArithmetic.rad(I1) + 1e-70
        # ∫_0^1 P_2 1 = 0 (Lebesgue measure is the left eigenvector for λ₁ = 1): the computed
        # ∫_0^1 P̂_2 1 is within √π ‖P_2 − P̂_2‖ of 0
        G = gauss_kuzmin_expansion([rp]; rho = 0.2, M_A = d2.resolvent_AK, beta_K = βK, eps_K = eps_K)
        @test G.alpha < 1 && G.P1_norm[1] >= G.proj_err[1]
        v = fn_values(G, [0, 1, 3], [1], [big"1.0", big"0.5"])
        @test abs(BallArithmetic.mid(v[(0, 1)][1])) <= BallArithmetic.rad(v[(0, 1)][1]) + G.sqrtpi * G.proj_err[1]
        @test abs(BallArithmetic.mid(v[(1, 1)][2]) - BallArithmetic.mid(v[(0, 1)][2]) * F.T[p, p]) <= 1e-60
        tot, t, m = fn_sup_error(G, 3, 1)
        @test tot >= t + m && t > 0 && m > 0
        @test tail_bound(G, 4) < tail_bound(G, 3)
        @test mode_error(G, 1, 0) == G.proj_err[1]
        @test fn_sup_error(G, 3, 2)[3] == 0                # no mode with j ≥ 2
        @test_throws ErrorException fn_values(G, [1], [1], [1.5])   # outside [0, 1]
    end
end

# The warm start from a Schur pair of a leading block, real and padded with zeros: the first p
# right columns span an invariant subspace of the block, and each left column is a left
# eigenvector of the block for T[p, p].
@testset "schur_start_frame" begin
    setprecision(ArbFloat, 256)
    setprecision(BigFloat, 256) do
        K = 24
        A = real.(BallArithmetic.mid(assemble_gkw_ball(K)))
        n = K + 1
        F = schur(Complex{BigFloat}.(A))
        m = 6
        for side in (:right, :left)
            S = schur_start_frame(F.Z, F.T, m, n + 5; side)
            @test size(S) == (n + 5, m) && eltype(S) == BigFloat
            @test all(iszero, S[n+1:end, :])
            M = side === :right ? A : Matrix(transpose(A))
            for p in 1:m
                if side === :right
                    X = Matrix(qr(S[1:n, 1:p]).Q)[:, 1:p]
                    @test norm(M * X - X * (X' * M * X)) <= 1e-60
                else
                    v = S[1:n, p]
                    @test norm(M * v - real(F.T[p, p]) * v) <= 1e-60 * norm(v)
                end
            end
        end
        @test_throws ArgumentError schur_start_frame(F.Z, F.T, m, n - 1)
    end
end

# Float64 upper bounds of Arb balls, including one below the smallest Float64 (eps_K at K = 2048
# is about 1.6e-360 and used to be returned as 0.0).
@testset "Arb upper bounds" begin
    up = GKWExperiments._arb_to_float64_upper
    upb = GKWExperiments._arb_to_bigfloat_upper
    setprecision(BigFloat, 256) do
        tiny = ArbReal{1024}(2)^(-1200)
        @test up(tiny) == nextfloat(0.0)
        @test upb(tiny) >= setprecision(() -> BigFloat(2)^(-1200), BigFloat, 2048)
        for x in (ArbReal{1024}(1) / 3, ArbReal{256}(-2) / 7, ArbReal{64}(10)^300 / 7)
            exact = setprecision(() -> BigFloat(ArbNumerics.midpoint(x)), BigFloat, 2048)
            @test big(up(x)) >= exact && big(upb(x)) >= exact
        end
        @test up(ArbComplex{256}(1, 1) / 3) > 1 / 3
    end
end

# The assembly at the working precision plus K + 64 bits: radii at the rounding level of the
# working precision, and balls that intersect those of an assembly at the working precision.
@testset "assemble_gkw_ball precision" begin
    setprecision(ArbFloat, 256)
    setprecision(BigFloat, 256) do
        K = 96
        A = assemble_gkw_ball(K)
        A0 = assemble_gkw_ball(K; extra_bits = 0)
        @test precision(BallArithmetic.mid(A)[1, 1]) == 256
        @test maximum(BallArithmetic.rad(A)) <= big(2.0)^-250
        @test maximum(BallArithmetic.rad(A0)) > big(2.0)^-200
        @test all(abs.(BallArithmetic.mid(A) .- BallArithmetic.mid(A0)) .<=
                  BallArithmetic.rad(A) .+ BallArithmetic.rad(A0))
    end
end

# Checkpointed assembly: blocks of columns give the same balls as the whole matrix, and a run
# that finds some blocks saved assembles only the others.
@testset "assemble_gkw_ball checkpoints" begin
    setprecision(ArbFloat, 256)
    setprecision(BigFloat, 256) do
        K = 40
        A = assemble_gkw_ball(K)
        store = Dict{Tuple{Int,Int},Any}()
        saved = Tuple{Int,Int}[]
        save = (k1, k2, B) -> (store[(k1, k2)] = B; push!(saved, (k1, k2)))
        load = (k1, k2) -> get(store, (k1, k2), nothing)
        B = assemble_gkw_ball(K; block = 16, load_block = load, save_block = save)
        @test saved == [(0, 15), (16, 31), (32, 40)]
        @test BallArithmetic.mid(B) == BallArithmetic.mid(A) && BallArithmetic.rad(B) == BallArithmetic.rad(A)
        delete!(store, (16, 31)); empty!(saved)
        C = assemble_gkw_ball(K; block = 16, load_block = load, save_block = save)
        @test saved == [(16, 31)]
        @test BallArithmetic.mid(C) == BallArithmetic.mid(A) && BallArithmetic.rad(C) == BallArithmetic.rad(A)
    end
end

# The threaded products of the frame: M x and M^T x as the generic products give them.
@testset "threaded_matvecs" begin
    setprecision(BigFloat, 256) do
        M = big.(randn(37, 37)) ./ 3
        x = big.(randn(37))
        Mmul, Madj = threaded_matvecs(M)
        @test norm(Mmul(x) - M * x) <= 1e-70 && norm(Madj(x) - transpose(M) * x) <= 1e-70
        @test eltype(Mmul(x)) == BigFloat
    end
end
