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

import ..GKWDiscretization: gkw_matrix_direct_fast
import ..EigenspaceCertification: bigfloat_ball_to_float64_ball
import ..InfiniteDimensionalLift: one_sided_resolvent_bound, resolvent_bridge_condition,
    certified_resolvent_bound, projector_approximation_error_rigorous

export assemble_gkw_ball, refine_frame, far_block_bound, GKWDiscCertificate, certify_gkw_disc
export GKWProjectorCertificate, certify_gkw_projector

"""
    assemble_gkw_ball(K) -> BallMatrix{BigFloat}

The ``(K+1)\\times(K+1)`` matrix ``A_K`` of the GKW operator at ``s = 1`` in the basis
``(w-1)^j`` of ``H^2(D_1)``, an orthonormal basis, so that the spectral norm of a matrix is the
``H^2(D_1)`` norm of the operator it represents. The entries are Arb balls at the current
`ArbFloat` precision, converted to a BigFloat ball matrix at the current `BigFloat` precision with
their radii; the caller sets both precisions.
"""
function assemble_gkw_ball(K::Integer)
    M = gkw_matrix_direct_fast(ArbComplex(1.0, 0.0); K = K, threaded = true)
    Mb = BallMatrix(BigFloat, M)
    # at s = 1 the entries are real: a disc of centre c and radius r around a real number contains
    # it in the interval Re c ± r, so the real parts with the same radii enclose the matrix
    return BallMatrix(real.(mid(Mb)), rad(Mb))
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
        Q = Matrix(qr(Amr * Q).Q)[:, 1:size(Q, 2)]
    end
    return Q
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
    center::ComplexF64
    radius::Float64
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
    c = ComplexF64(c)
    ρ = Float64(ρ)
    cnt, okc, chk = count_disc(sc, c, ρ; kwargs...)
    floor = chk.ok ? chk.floor : 0.0
    RA = floor > 0 ? Float64(1 / big(floor), RoundUp) : Inf
    zmin = Float64(abs(big(real(c)) + im * big(imag(c))) - big(ρ), RoundDown)
    RLK = isfinite(RA) ? one_sided_resolvent_bound(RA, B_norm, zmin) : Inf
    ok_b, α = isfinite(RLK) ? resolvent_bridge_condition(RLK, eps_K) : (false, Inf)
    RL, ok_r = ok_b ? certified_resolvent_bound(RLK, eps_K) : (Inf, false)
    return GKWDiscCertificate(c, ρ, cnt, okc, floor, RA, RLK, RL, Float64(eps_K, RoundUp),
        Float64(B_norm, RoundUp), α, ok_b && ok_r)
end

@doc raw"""
    GKWProjectorCertificate

The Riesz projector ``P_j := P_L(\Gamma_j)`` of ``L`` for the circle ``\Gamma_j = \{|z - c| = \rho\}``,
on the vectors ``e_k = (w-1)^k``, ``0 \le k \le K``, of ``\operatorname{Ran}\Pi_K``:

- `col` encloses ``P_j e_0`` (``e_0 = \mathbf 1``): the Taylor coefficients at ``1`` of
  ``P_j\mathbf 1``, indices ``0, \dots, K``, each entry a ball;
- `row` encloses ``e_0^* P_j e_k`` for ``k = 0, \dots, K``; for a simple eigenvalue
  ``P_j = v_j \otimes \ell_j`` with ``v_j`` normalised by ``e_0^* v_j = 1``, so `row[k+1]` encloses
  ``\ell_j(e_k)``, `row[1]` = `col[1]` encloses ``\ell_j(\mathbf 1)``, and `col / row[1]` the
  coefficients of ``v_j``;
- `err` bounds ``\|P_j - Q P_H M^{-1} Q^*\|`` on ``\operatorname{Ran}\Pi_K``, the sum of
  `theta` (``P_L - P_{L_K}``, the bridge, `projector_approximation_error_rigorous` with the bound on
  ``\|R_{L_K}\|``), `e` (``P_{A_K} - P_0``, Proposition prop:projector of the reverse Ritz paper,
  CertifiedPseudospectra's `certify_projector`); the enclosure of ``P_H`` (`f`) is carried in the
  balls of `col` and `row`, and `err` is added to every radius.

Here ``P_{L_K} x = P_{A_K} x`` for ``x \in \operatorname{Ran}\Pi_K`` (lem:one-sided-resolvent),
``P_0 = Z P_{G_{11}}(\Gamma_j) Z^*`` because ``\Gamma_j`` and its interior lie in ``\{|z| > \bar g\}``,
and ``Z P_{G_{11}} Z^* = Q P_H M^{-1} Q^*`` with ``M = Q^*Q``, ``H = M^{-1} Q^*A_KQ`` and
``Q = ZS``, ``S = M^{1/2}``: ``G_{11} = S^{-1}Q^*A_KQS^{-1} = S H S^{-1}``, so
``P_{G_{11}} = S P_H S^{-1}``. ``P_H`` is enclosed by BallArithmetic's
`compute_spectral_projector_schur` (ordered Schur form in BigFloat, Sylvester enclosure, and the
error ``\|P_H - P_c\|`` from a resolvent bound on ``\Gamma_j``: ``\|(z - H)^{-1}\| \le \kappa(S)/\sigma_{11}``,
``\kappa(S) \le ((1+\alpha)/(1-\alpha))^{1/2}``).

The bound is rigorous but, for a frame invariant on the right only, not small: `e` is
``r M M_0 \max(\gamma_1, \gamma_2)`` and ``\gamma_1 = \|G_{12}\|`` is of order ``10^{-1}`` for the GKW
matrix, because the left eigenvectors do not lie in the range of ``Q``. At ``K = 48`` the radius of
``\ell_2(\mathbf 1)`` is about ``1.6``. Which route replaces it is open (2026-12-05).
"""
struct GKWProjectorCertificate
    center::ComplexF64
    radius::Float64
    count::Int
    col::Vector
    row::Vector
    theta::Float64
    e::Float64
    err::Float64
    ok::Bool
end

"""
    certify_gkw_projector(sc, disc::GKWDiscCertificate) -> GKWProjectorCertificate

The projector of [`GKWProjectorCertificate`](@ref) for the circle of `disc`, which must carry a
certified count (`disc.count_ok`) and bridge (`disc.bridge_ok`).
"""
function certify_gkw_projector(sc, disc::GKWDiscCertificate)
    c, ρ = disc.center, disc.radius
    T = real(eltype(mid(sc.G)))
    bad = GKWProjectorCertificate(c, ρ, disc.count_AK, Ball[], Ball[], Inf, Inf, Inf, false)
    (disc.count_ok && disc.bridge_ok && disc.count_AK >= 1) || return bad
    pc = certify_projector(sc, c, ρ; region = :interior)
    pc.ok || return bad
    # P_L − P_{L_K}: the bridge term on the circle, with the bound on ‖R_{L_K}‖
    θ, okθ = projector_approximation_error_rigorous(2 * ρ * Float64(π, RoundUp) * (1 + 2eps()),
        disc.resolvent_LK, disc.eps_K)
    okθ || return bad
    # M^{-1} = I + E, ‖E‖ ≤ α/(1 − α): an identity ball with that radius in every entry
    k = sc.k
    α = big(sc.α)
    rE = setrounding(BigFloat, RoundUp) do
        α / (1 - α)
    end
    Minv = BallMatrix(Matrix{T}(I, k, k), fill(T(rE), k, k))
    H = Minv * sc.G
    # resolvent of H on the circle: κ(S)/σ11, κ(S) ≤ ((1+α)/(1−α))^{1/2}
    κS = setrounding(BigFloat, RoundUp) do
        sqrt((1 + α) / (1 - α))
    end
    σ11 = pc.check.minσ11
    σ11 > 0 || return bad
    RH = setrounding(BigFloat, RoundUp) do
        κS / big(σ11)
    end
    Hc = BallMatrix(Complex{T}.(mid(H)), rad(H))
    ev = eigvals(mid(Hc))
    idx = findall(λ -> abs(λ - c) < ρ, ev)
    length(idx) == disc.count_AK || return bad
    F = schur(mid(Hc))
    pos = findall(λ -> abs(λ - c) < ρ, diag(F.T))
    PH = compute_spectral_projector_schur(Hc, pos; resolvent_bound = RH, contour_radius = ρ,
        schur_data = (F.Z, F.T)).projector
    Qb = BallMatrix(Matrix{Complex{T}}(sc.Q))
    Qh = BallMatrix(Matrix(adjoint(mid(Qb))))
    W = Qb * (PH * (Minv * Qh))                  # Q P_H M^{-1} Q*
    err = Float64(big(θ) + big(pc.bound), RoundUp)
    widen(v) = [Ball(mid(x), setrounding(() -> rad(x) + T(err), T, RoundUp)) for x in v]
    col = widen(W[:, 1])
    row = widen(W[1, :])
    return GKWProjectorCertificate(c, ρ, disc.count_AK, col, row, θ, pc.bound, err, true)
end

end # module
