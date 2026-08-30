# Quick test: compare compute_spectral_coefficient vs direct triangular solve
# for a few eigenvalues at K=512.
#
# Loads cached Schur data, runs both methods, compares results.

using GKWExperiments
using BallArithmetic
using GenericSchur
using LinearAlgebra
using Printf
using Serialization

const K         = 512
const PRECISION = 1024
const n         = K + 1
const NUM_TEST  = 5   # test first 5 eigenvalues

setprecision(BigFloat, PRECISION)

const DATA_DIR = joinpath(@__DIR__, "..", "data")
const CACHE_BALL_BF    = joinpath(DATA_DIR, "ball_matrix_bf_K$(K)_P$(PRECISION).jls")
const CACHE_SCHUR_CERT = joinpath(DATA_DIR, "schur_cert_K$(K)_P$(PRECISION).jls")

# --- Load cached data ---
@info "Loading BallMatrix..."
A_ball_bf = Serialization.deserialize(CACHE_BALL_BF)
@info "  Size: $(size(A_ball_bf))"

@info "Loading certified Schur..."
cert_cache = Serialization.deserialize(CACHE_SCHUR_CERT)
Q_bf       = cert_cache[:Q_bf]
T_bf       = cert_cache[:T_bf]
sorted_idx = cert_cache[:sorted_idx]
@info "  Loaded Q, T, sorted_idx"

const BF_ONE = one(BigFloat)
const BF_TWO = BigFloat(2)

# --- ordschur helpers (BigFloat, not in LAPACK) ---
function swap_schur_1x1!(T::AbstractMatrix, Q::AbstractMatrix, k::Int)
    nn = size(T, 1)
    a, b, c = T[k, k], T[k+1, k+1], T[k, k+1]
    x = (b - a) / c
    nrm = sqrt(one(x) + x * conj(x))
    cs, sn = one(x) / nrm, x / nrm
    for j in 1:nn
        t1, t2 = T[k, j], T[k+1, j]
        T[k, j]   = conj(cs) * t1 + conj(sn) * t2
        T[k+1, j] = -sn * t1 + cs * t2
    end
    for i in 1:nn
        t1, t2 = T[i, k], T[i, k+1]
        T[i, k]   = t1 * cs + t2 * sn
        T[i, k+1] = -t1 * conj(sn) + t2 * cs
    end
    for i in 1:nn
        q1, q2 = Q[i, k], Q[i, k+1]
        Q[i, k]   = q1 * cs + q2 * sn
        Q[i, k+1] = -q1 * conj(sn) + q2 * cs
    end
    T[k+1, k] = zero(eltype(T))
end

function bigfloat_ordschur(T, Q, target_pos::Int)
    T_ord, Q_ord = copy(T), copy(Q)
    for k in (target_pos - 1):-1:1
        swap_schur_1x1!(T_ord, Q_ord, k)
    end
    for i in 2:size(T_ord, 1), j in 1:i-1
        T_ord[i, j] = zero(eltype(T_ord))
    end
    return T_ord, Q_ord
end

println()
println("=" ^ 100)
println("COMPARING: direct triangular solve vs compute_spectral_coefficient")
println("  K=$K, P=$PRECISION, testing $NUM_TEST eigenvalues")
println("=" ^ 100)
println()

# Header
@printf("  %3s  %22s  %22s  %12s  %22s  %12s  %12s\n",
    "j", "ell_direct", "ell_miyajima", "miyajima_rad", "difference", "solve_resid", "time_miy")
println("-" ^ 120)

for j in 1:NUM_TEST
    # 1. ordschur
    target_pos = sorted_idx[j]
    T_ord, Q_ord = bigfloat_ordschur(T_bf, Q_bf, target_pos)
    lambda_j = T_ord[1, 1]

    # --- Method A: Direct triangular solve ---
    q = conj.(Q_ord[1, :])
    q1 = q[1]
    q_rest = q[2:n]
    T12 = T_ord[1, 2:n]
    T22 = T_ord[2:n, 2:n]
    z = (T22 - lambda_j * I) \ q_rest
    ell_direct = real(q1 - sum(T12 .* z))
    solve_resid = BigFloat(norm((T22 - lambda_j * I) * z - q_rest))

    # --- Method B: compute_spectral_coefficient ---
    e1_bf = zeros(Complex{BigFloat}, n)
    e1_bf[1] = one(Complex{BigFloat})

    t_miy = time()
    result = compute_spectral_coefficient(A_ball_bf, e1_bf, 1:1;
        ordered_schur_data=(Q_ord, T_ord, 1))
    dt_miy = time() - t_miy

    coeff = result.coefficients
    ell_miyajima = real(BallArithmetic.mid(coeff)[1])
    miyajima_rad = BallArithmetic.rad(coeff)[1]

    diff = abs(ell_direct - ell_miyajima)

    @printf("  %3d  %+22.14e  %+22.14e  %12.4e  %22.4e  %12.2e  %10.1fs\n",
            j, Float64(ell_direct), Float64(ell_miyajima), Float64(miyajima_rad),
            Float64(diff), Float64(solve_resid), dt_miy)
    flush(stdout)
end

println("-" ^ 120)
println("\nDone.")
