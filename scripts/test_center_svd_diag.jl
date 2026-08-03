#!/usr/bin/env julia
"""Diagnostic: what does the BigFloat SVD + Miyajima give for T₂₂ at j=21?"""

using GKWExperiments, BallArithmetic, ArbNumerics, LinearAlgebra, Printf, Serialization

setprecision(ArbFloat, 512); setprecision(BigFloat, 512)

const K = 256
println("Loading cached Schur (K=256, P=512)...")
cache = joinpath(@__DIR__, "..", "data", "bigfloat_schur_K256_P512.jls")
d = Serialization.deserialize(cache)
Q_bf = d[:Q_bf]; T_bf = d[:T_bf]
n = size(T_bf, 1)
println("n = $n")

T_diag = diag(T_bf)
sorted_idx = sortperm(abs.(real.(T_diag)), rev=true)

# Test j=21 (p = sorted_idx[21])
j = 21
p = sorted_idx[j]
λ_tgt_bf = T_diag[p]
println("j=$j, p=$p, λ_j = $(ComplexF64(λ_tgt_bf))")

# ordschur_ball
select = falses(n); select[p] = true
Q_ball = BallMatrix(Q_bf); T_ball = BallMatrix(T_bf)
println("Running ordschur_ball ($(p-1) swaps)...")
t0 = time()
T_ord = ordschur_ball(Q_ball, T_ball, select)
@printf("ordschur_ball done in %.1fs\n", time()-t0)

T_mid = BallArithmetic.mid(T_ord.T); T_rad = BallArithmetic.rad(T_ord.T)
println("T_ord[1,1] = ", T_mid[1,1], " rad = ", T_rad[1,1])
println("max T_rad = ", maximum(T_rad))
println("max T_mid (off-diag) = ", maximum(abs.(T_mid[2:end, 1])))

# Extract T₂₂
T22_mid = T_mid[2:n, 2:n]; T22_rad = T_rad[2:n, 2:n]
T22_shift_mid = T22_mid .- λ_tgt_bf
println("T22_shift_mid diagonal (first 5): ", [T22_shift_mid[i,i] for i in 1:5])
println("max |T22_rad|: ", maximum(T22_rad))

println("\nComputing svd(T22_shift_mid) [$(n-1)×$(n-1) Complex{BigFloat}]...")
t0 = time()
svdA = svd(T22_shift_mid)
@printf("svd done in %.1fs\n", time()-t0)
@printf("Singular values: max=%.4e, min=%.4e\n",
        Float64(svdA.S[1]), Float64(svdA.S[end]))

# Check orthogonality
U_ball = BallMatrix(svdA.U); Vt_ball = BallMatrix(svdA.Vt); V_ball = BallMatrix(svdA.V)
T22_shift_ball = BallMatrix(T22_shift_mid, T22_rad)

println("\nComputing verification terms...")
t0 = time()
E = U_ball * BallMatrix(Diagonal(svdA.S)) * Vt_ball - T22_shift_ball
normE = upper_bound_L2_opnorm(E)
@printf("normE = %.4e  [%.1fs]\n", Float64(normE), time()-t0)

t0 = time()
F = Vt_ball * V_ball - I
normF = upper_bound_L2_opnorm(F)
@printf("normF = %.4e  [%.1fs]\n", Float64(normF), time()-t0)

t0 = time()
G = U_ball' * U_ball - I
normG = upper_bound_L2_opnorm(G)
@printf("normG = %.4e  [%.1fs]\n", Float64(normG), time()-t0)

σ_min = Float64(svdA.S[end])
σ_lower_M1 = σ_min * sqrt((1 - Float64(normF)) * (1 - Float64(normG))) - Float64(normE)
@printf("\nMiyajima M1 lower bound: σ_min × √((1-F)(1-G)) - normE = %.4e\n", σ_lower_M1)
@printf("circle radius = %.4e\n", Float64(abs(T_diag[sorted_idx[j+1]] - T_diag[p])) / 2)
println("\nDone.")
