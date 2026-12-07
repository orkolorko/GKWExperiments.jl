"""
    GaussSpectrum

The certification of the leading eigenvalues of the Gauss-Kuzmin-Wirsing operator
``L : H^2(D_1) \\to H^2(D_1)`` through the reverse Ritz splitting of its truncation, in named
stages that a driver calls in order:

1. [`assemble_gkw_ball`](@ref): the matrix ``A_K`` of ``\\Pi_K L`` on ``\\operatorname{Ran}\\Pi_K``
   as a real BigFloat ball matrix (Hurwitz zeta values in Arb, `gkw_matrix_direct_fast`);
2. [`refine_frame`](@ref): a frame ``Q``, built in Float64 by CertifiedPseudospectra's
   `two_sided_frame` and refined in BigFloat by block subspace iteration;
3. [`far_block_bound`](@ref): ``\\bar g \\ge \\|G_{22}\\|`` and ``\\bar a \\ge \\|A_K\\|`` by one
   rigorous SVD each, after which CertifiedPseudospectra's `certify_split` gives the
   couplings and the compression;
4. [`certify_gkw_disc`](@ref): for a disc ``D(c, \\rho)``, the number of eigenvalues of ``A_K`` in it
   (`count_disc`, Proposition prop:count of the reverse Ritz paper), the resolvent of ``A_K`` on its
   boundary, and the resolvent bridge to ``L`` on the one-sided truncation (`N(z)`,
   lem:one-sided-resolvent), which carries the count to ``L``.

The reverse Ritz paper: I. Nisoli, *The reverse Ritz inclusion: computable bounds on the
pseudospectra of an operator by those of a finite-rank compression*, arXiv:2610.30530 (2026).
"""
module GaussSpectrum

using LinearAlgebra
using ArbNumerics
using BallArithmetic
using CertifiedPseudospectra

import ..GKWDiscretization: gkw_matrix_direct_fast, gkw_direct_tables, gkw_direct_column!
import ..EigenspaceCertification: bigfloat_ball_to_float64_ball
import ..InfiniteDimensionalLift: one_sided_resolvent_bound, resolvent_bridge_condition,
    certified_resolvent_bound

export assemble_gkw_ball, refine_frame, threaded_matvecs, far_block_bound, GKWDiscCertificate,
    certify_gkw_disc

"""
    assemble_gkw_ball(K; extra_bits = K + 64, block = 64, load_block = nothing,
                      save_block = nothing) -> BallMatrix{BigFloat}

The ``(K+1)\\times(K+1)`` matrix ``A_K`` of the GKW operator at ``s = 1`` in the basis
``(w-1)^j`` of ``H^2(D_1)``, an orthonormal basis, so that the spectral norm of a matrix is the
``H^2(D_1)`` norm of the operator it represents, as a BigFloat ball matrix at the current BigFloat
precision.

The entries are Arb balls (`gkw_matrix_direct_fast`) computed at the current `ArbFloat` working
precision plus `extra_bits`. Column ``k`` is an alternating sum with the binomial coefficients
``\\binom{k}{j}``. At a fixed precision the radii grow by about one bit per column: at 1024 bits
and ``K = 2048`` the largest radius was ``7 \\cdot 10^{-241}`` in column 256, ``1.1 \\cdot 10^{-9}``
in column 1024 and ``5 \\cdot 10^{299}`` in column 2049; at ``1024 + 256 + 64`` bits and
``K = 256`` it was ``2^{-1117}``. The
balls are read into BigFloat at their own precision, where the conversion is exact, and then
rounded to the current BigFloat precision with the rounding error added to the radii
(`BallArithmetic._convert_to_precision`).

Checkpoints: when `load_block` or `save_block` is given, the columns are assembled in blocks of
`block` (0-based columns `k1:k2`). `load_block(k1, k2)` returns the finished block as a
`BallMatrix{BigFloat}` or `nothing`; a block it does not return is assembled and passed to
`save_block(k1, k2, B)`. Each block is converted exactly as the whole matrix is, so the result is
the same entry for entry.
"""
function assemble_gkw_ball(K::Integer; extra_bits::Integer = K + 64, block::Integer = 64,
        load_block = nothing, save_block = nothing)
    P = ArbNumerics.workingprecision(ArbFloat) + extra_bits
    s = ArbComplex{P}(1.0, 0.0)
    if load_block === nothing && save_block === nothing
        return _arb_to_working_balls(gkw_matrix_direct_fast(s; K = K, threaded = true), P)
    end
    ζtab, R = gkw_direct_tables(s; K = K)
    n = K + 1
    parts = BallMatrix{BigFloat}[]
    for k1 in 0:block:K
        k2 = min(k1 + block - 1, K)
        B = load_block === nothing ? nothing : load_block(k1, k2)
        if B === nothing
            M = Matrix{ArbComplex{P}}(undef, n, k2 - k1 + 1)
            Threads.@threads for k in k1:k2
                gkw_direct_column!(M, k, K, R, ζtab; col = k - k1 + 1)
            end
            B = _arb_to_working_balls(M, P)
            save_block === nothing || save_block(k1, k2, B)
        end
        push!(parts, B)
    end
    return BallMatrix(reduce(hcat, mid.(parts)), reduce(hcat, rad.(parts)))
end

# Arb balls at precision P to real BigFloat balls at the current BigFloat precision: read at
# P + 64 bits (exact), real parts with the same radii (the entries are real at s = 1, and a disc
# of centre c and radius r around a real number contains it in Re c ± r), then rounded with the
# rounding error added to the radii.
function _arb_to_working_balls(M::AbstractMatrix, P::Integer)
    Mb = setprecision(BigFloat, P + 64) do
        B = BallMatrix(BigFloat, M)
        BallMatrix(real.(mid(B)), rad(B))
    end
    return BallArithmetic._convert_to_precision(Mb, precision(BigFloat))
end

"""
    refine_frame(A::BallMatrix, Q0::AbstractMatrix; steps) -> Matrix{BigFloat}

`steps` steps of block subspace iteration ``Q \\leftarrow \\operatorname{orth}(A Q)`` in BigFloat
on the midpoint of `A`, from the frame `Q0` (for instance the Float64 `two_sided_frame`). Nothing
about the result needs to be certified: every quantity the certificate uses is certified for the
frame actually returned (`frame_data`).
"""
function refine_frame(A::BallMatrix, Q0::AbstractMatrix; steps::Integer)
    Am = mid(A)
    T = real(eltype(Am))
    Q = Matrix(qr(Matrix{T}(real.(Q0))).Q)[:, 1:size(Q0, 2)]
    Amr = eltype(Am) <: Complex ? real.(Am) : Am
    for _ in 1:steps
        Y = similar(Q)
        Threads.@threads for j in axes(Q, 2)      # BigFloat products are generic: one column a task
            Y[:, j] = Amr * Q[:, j]
        end
        Q = Matrix(qr(Y).Q)[:, 1:size(Q, 2)]
    end
    return Q
end

"""
    threaded_matvecs(M::AbstractMatrix{<:Real}) -> (Mmul, Madj)

`Mmul(x) = M x` and `Madj(x) = M^T x` for a real matrix of generic element type (BigFloat), one
entry of the result a task: `Mmul` reads the columns of a stored transpose, `Madj` those of `M`,
so both run over contiguous columns. Floating point, for the frame (`two_sided_frame` with
`T = BigFloat`); nothing certified is formed with them.
"""
function threaded_matvecs(M::AbstractMatrix{<:Real})
    Mt = Matrix(transpose(M))
    function prod(C, x)
        y = Vector{promote_type(eltype(C), eltype(x))}(undef, size(C, 2))
        Threads.@threads for i in axes(C, 2)
            y[i] = dot(view(C, :, i), x)
        end
        return y
    end
    return x -> prod(Mt, x), x -> prod(M, x)
end

"""
    far_block_bound(A::BallMatrix, Q) -> (gbar, abar)

`gbar ≥ ‖G22‖` and `abar ≥ ‖A‖`, Float64 upper bounds. ``G_{22} = P_\\perp A P_\\perp`` with
``P_\\perp`` the orthogonal projector onto ``(\\operatorname{ran} Q)^\\perp``; since
``P_\\perp = P_\\perp (I - QQ^*) = (I - QQ^*) P_\\perp`` and ``\\|P_\\perp\\| \\le 1``,
``\\|G_{22}\\| \\le \\|(I - QQ^*) A (I - QQ^*)\\|``, whatever the orthogonality defect of `Q`. That
matrix is formed in BigFloat balls as ``A - Q(Q^*A) - (AQ)Q^* + Q(Q^*AQ)Q^*`` (``n^2 k``
operations), converted outward to Float64 balls, and bounded by one rigorous SVD
(`svd_bound_L2_opnorm`); its entries are small, and Float64 keeps their relative accuracy.
"""
function far_block_bound(A::BallMatrix, Q::AbstractMatrix)
    Qb = BallMatrix(Matrix{BigFloat}(Q))
    QA = Qb' * A
    AQ = A * Qb
    G22 = A - Qb * QA - AQ * Qb' + Qb * (QA * Qb) * Qb'
    gbar = svd_bound_L2_opnorm(bigfloat_ball_to_float64_ball(G22))
    abar = svd_bound_L2_opnorm(bigfloat_ball_to_float64_ball(A))
    return Float64(gbar, RoundUp), Float64(abar, RoundUp)
end

"""
    GKWDiscCertificate

What [`certify_gkw_disc`](@ref) proves about the disc ``D(c, \\rho)``. `count_AK` eigenvalues of
``A_K`` lie in it (`count_ok`); `floor ≤ σ_min(A_K − z)` on its boundary, so
`resolvent_AK = 1/floor ≥ ‖(zI − A_K)^{-1}‖`; `resolvent_LK ≥ ‖(zI − Π_K L)^{-1}‖` there
(lem:one-sided-resolvent, with `B_norm ≥ ‖Π_K L(I − Π_K)‖`); `alpha = ε_K · resolvent_LK`, and when
`alpha < 1` (`bridge_ok`) the boundary lies in ``\\rho(L)``, ``\\|(zI - L)^{-1}\\| \\le``
`resolvent_L` on it, and ``L`` has `count_AK` eigenvalues in the disc, counted with algebraic
multiplicity (the nonzero eigenvalues of ``\\Pi_K L`` are those of ``A_K``, and the homotopy
``\\Pi_K L + t(L - \\Pi_K L)``, ``t \\in [0,1]``, keeps the boundary in the resolvent set).
"""
struct GKWDiscCertificate
    center::Number
    radius::Real
    count_AK::Int
    count_ok::Bool
    floor::Float64
    resolvent_AK::Float64
    resolvent_LK::Float64
    resolvent_L::Float64
    eps_K::Float64
    B_norm::Float64
    alpha::Float64
    bridge_ok::Bool
end

"""
    certify_gkw_disc(sc, c, ρ; eps_K, B_norm, kwargs...) -> GKWDiscCertificate

The disc ``D(c, \\rho)`` for the split certificate `sc` of ``A_K`` (CertifiedPseudospectra's
`certify_split`): `count_disc` gives the number of eigenvalues of ``A_K`` inside and a certified
floor of ``\\sigma_{\\min}(A_K - z)`` on the circle; then the bridge to ``L`` as in
[`GKWDiscCertificate`](@ref), with ``|z| \\ge |c| - \\rho`` on the circle. `eps_K ≥ ‖L − Π_K L‖`
(`compute_Δ`), `B_norm ≥ ‖Π_K L (I − Π_K)‖` (``C_2`` will do). `kwargs` go to `count_disc`.
"""
function certify_gkw_disc(sc, c::Number, ρ::Real; eps_K::Real, B_norm::Real, kwargs...)
    # a centre or radius in BigFloat keeps the circle in BigFloat (CertifiedPseudospectra)
    cnt, okc, chk = count_disc(sc, c, ρ; kwargs...)
    c, ρ = chk.center, chk.radius
    floor = chk.ok ? chk.floor : 0.0
    RA = floor > 0 ? Float64(1 / big(floor), RoundUp) : Inf
    zmin = setrounding(BigFloat, RoundDown) do
        Float64(abs(Complex{BigFloat}(c)) - BigFloat(ρ), RoundDown)
    end
    RLK = isfinite(RA) ? one_sided_resolvent_bound(RA, B_norm, zmin) : Inf
    ok_b, α = isfinite(RLK) ? resolvent_bridge_condition(RLK, eps_K) : (false, Inf)
    RL, ok_r = ok_b ? certified_resolvent_bound(RLK, eps_K) : (Inf, false)
    return GKWDiscCertificate(c, ρ, cnt, okc, floor, RA, RLK, RL, Float64(eps_K, RoundUp),
        Float64(B_norm, RoundUp), α, ok_b && ok_r)
end

end # module
