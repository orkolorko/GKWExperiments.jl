#!/usr/bin/env julia
"""Quick test of certify_eigenvalue_schur_center_svd for j=21,30,50 at K=256."""

using GKWExperiments, BallArithmetic, ArbNumerics, LinearAlgebra, Printf

setprecision(ArbFloat, 512); setprecision(BigFloat, 512)

const K = 256
println("Building A at K=$K...")
s_arb = ArbComplex(1.0, 0.0)
M_arb = gkw_matrix_direct(s_arb; K=K)
A_center = Float64.(real.(BallArithmetic.mid(arb_to_ball_matrix(M_arb))))
A_high = BallMatrix(Complex{Float64}.(A_center))

println("Computing Schur data (BigFloat, 512-bit)...")
t0 = time()
A_bf = float64_ball_to_bigfloat_ball(A_high)
sd_bf = compute_schur_and_error(A_bf)
@printf("Schur done in %.1fs\n\n", time() - t0)

@printf("  %3s  %+20s  %10s  %10s  %10s  %6s  %8s\n",
        "j", "λ_j", "R_T₁₁", "R_T₂₂", "α", "cert", "time(s)")
println("-"^80)

for j in [21, 25, 30, 40, 50]
    t1 = time()
    res = certify_eigenvalue_schur_center_svd(A_high, j; K=K, schur_data_bf=sd_bf)
    dt = time() - t1
    @printf("  %3d  %+20.12e  %10.3e  %10.3e  %10.3e  %6s  %8.1f\n",
            j, real(res.eigenvalue_center), res.max_resolvent_T11, res.max_resolvent_T22,
            res.small_gain_factor, res.is_certified ? "OK" : "FAIL", dt)
    flush(stdout)
end
println("-"^80)
println("\nDone.")
