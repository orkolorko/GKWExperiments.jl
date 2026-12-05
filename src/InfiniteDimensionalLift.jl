"""
    InfiniteDimensionalLift

Rigorous finite-to-infinite dimensional certification for the GKW transfer operator.

This module implements the resolvent bridge and spectral stability framework from
the reference paper, allowing certified bounds on the spectrum of the infinite-dimensional
operator L_r : H²(D_r) → H²(D_r) from finite-dimensional Galerkin approximations.

All computations work in a single Hardy space H²(D_r) for r ∈ {1, 3/2}.

# Key Results Implemented

1. **Truncation Error** (Corollary 4.1): ‖L_r - A_k‖_{(r)} ≤ C₂(2/3)^{K+1}

2. **Resolvent Bridge** (Lemma 4): If ε_K ‖R_{A_k}(z)‖_{(r)} < 1, then z ∈ ρ(L_r)

3. **Projector Approximation**: Bound on ‖P_{L_r}(Γ) - P_{A_k}(Γ)‖_{(r)}

4. **Newton-Kantorovich Error Bounds**: Rigorous eigenvalue/eigenvector error in H²(D_r)
"""
module InfiniteDimensionalLift

using LinearAlgebra
using ArbNumerics
using BallArithmetic
using CertifiedPseudospectra

import ..Constants: compute_C2, compute_beta_K, compute_Δ, h2_whiten
import ..Constants: _arb_to_float64_upper
import ..EigenspaceCertification: GKWEigenCertificationResult, arb_to_ball_matrix
import ..EigenspaceCertification: float64_ball_to_bigfloat_ball, bigfloat_ball_to_float64_ball
import ..Polynomials: polyval, polyval_derivative

# Import CertifScripts for resolvent certification
using CertifiedPseudospectra.CertifScripts: CertificationCircle, run_certification,
    run_certification_parametric, run_certification_ogita,
    compute_schur_and_error

export InfiniteDimCertificationResult
export resolvent_bridge_condition, certified_resolvent_bound, one_sided_resolvent_bound
export eigenvalue_inclusion_radius, projector_approximation_error
export newton_kantorovich_error
export certify_eigenvalue_lift, verify_spectral_gap
export OrdschurDirectResult, certify_eigenvalue_ordschur_direct, certify_eigenvalue_schur_direct,
       certify_eigenvalue_schur_center_svd
export TwoStageCertificationResult, reverse_transfer_resolvent_bound
export projector_approximation_error_rigorous

# ============================================================================
# Result Types
# ============================================================================

"""
    InfiniteDimCertificationResult

Result of the finite-to-infinite dimensional eigenvalue certification.

All norms are in the H²(D_r) space for the specified `hardy_space_radius`.

# Fields
- `eigenvalue_center`: Approximate eigenvalue from discretization
- `eigenvalue_radius`: Rigorous error bound |λ_true - λ_approx|
- `eigenvalue_ball`: Ball containing the true eigenvalue
- `eigenvector_error`: Bound on ‖v_true - v_approx‖_{(r)}
- `truncation_error`: ε_K = C₂(2/3)^{K+1}
- `resolvent_bound`: Certified bound on ‖(zI - L_r)⁻¹‖_{(r)} on contour
- `small_gain_factor`: α = ε_K · ‖R_{A_k}‖ (must be < 1 for certification)
- `is_certified`: Whether the eigenvalue is rigorously certified
- `discretization_size`: K+1 (matrix size)
- `hardy_space_radius`: r ∈ {1, 3/2} for H²(D_r)
- `C2_bound`: Operator norm bound C₂
"""
struct InfiniteDimCertificationResult
    eigenvalue_center::ComplexF64
    eigenvalue_radius::Float64
    eigenvalue_ball::Ball{Float64, ComplexF64}
    eigenvector_error::Float64
    truncation_error::Float64
    resolvent_bound::Float64
    small_gain_factor::Float64
    is_certified::Bool
    discretization_size::Int
    hardy_space_radius::Float64
    C2_bound::Float64
end

function Base.show(io::IO, result::InfiniteDimCertificationResult)
    println(io, "Infinite-Dimensional Eigenvalue Certification")
    println(io, "=============================================")
    println(io, "Eigenvalue: $(result.eigenvalue_center) ± $(result.eigenvalue_radius)")
    println(io, "Certified: $(result.is_certified)")
    println(io, "")
    println(io, "Small-gain factor α = $(result.small_gain_factor)")
    println(io, "Truncation error ε_K = $(result.truncation_error)")
    println(io, "Resolvent bound = $(result.resolvent_bound)")
    println(io, "Eigenvector error = $(result.eigenvector_error)")
    println(io, "")
    println(io, "Hardy space: H²(D_{$(result.hardy_space_radius)})")
    println(io, "Matrix size: $(result.discretization_size)")
    println(io, "C₂ bound: $(result.C2_bound)")
end

# ============================================================================
# Core Resolvent Bridge Functions
# ============================================================================

# Directed rounding for the scalar bounds below: BigFloat at 256 bits with an explicit
# rounding mode (Base supports it for BigFloat), returned as Float64 rounded the same way.
_up(f) = Float64(setrounding(f, BigFloat, RoundUp), RoundUp)
_down(f) = Float64(setrounding(f, BigFloat, RoundDown), RoundDown)
_bf(x) = BigFloat(x)

"""
    one_sided_resolvent_bound(resolvent_A::Real, B_norm::Real, zmin::Real) -> Float64

Upper bound on ``\\|(zI - L_K)^{-1}\\|`` for the one-sided truncation ``L_K = \\Pi_K L`` of the
paper (Lemma lem:one-sided-resolvent). In the orthogonal splitting
``H^2(D_1) = \\operatorname{Ran}\\Pi_K \\oplus \\operatorname{Ran}(I-\\Pi_K)``,
``L_K = \\begin{pmatrix} A & B \\\\ 0 & 0 \\end{pmatrix}`` with ``A = A_K`` and
``B = \\Pi_K L (I - \\Pi_K)``, so that
``(zI - L_K)^{-1} = \\begin{pmatrix} R_A & R_A B/z \\\\ 0 & 1/z \\end{pmatrix}``,
``R_A = (zI - A)^{-1}``, and
```math
\\|(zI - L_K)^{-1}\\| \\le N(z) := \\Bigl(\\|R_A\\|^2\\bigl(1 + \\|B\\|^2/|z|^2\\bigr) + 1/|z|^2\\Bigr)^{1/2}
```
(Cauchy-Schwarz on the first row). `resolvent_A ≥ ‖R_A(z)‖`, `B_norm ≥ ‖B‖` and
`0 < zmin ≤ |z|` are bounds valid on the whole contour; the right-hand side increases in the
first two and decreases in `zmin`, and is evaluated rounding up. For the GKW operator
``\\|B\\| \\le \\beta_K`` ([`compute_beta_K`](@ref)), the default of the callers below.
"""
function one_sided_resolvent_bound(resolvent_A::Real, B_norm::Real, zmin::Real)
    zmin > 0 || return Inf
    return _up() do
        z2lo = setrounding(BigFloat, RoundDown) do
            _bf(zmin)^2
        end
        Ra = _bf(resolvent_A)
        sqrt(Ra^2 * (1 + _bf(B_norm)^2 / z2lo) + 1 / z2lo)
    end
end

"""
    resolvent_bridge_condition(resolvent_LK::Real, truncation_error::Real) -> (ok, α)

Small-gain condition of the resolvent bridge: `α = ε_K · ‖(zI − L_K)⁻¹‖ < 1` gives
`z ∈ ρ(L)`. `resolvent_LK` must bound the resolvent of the one-sided truncation `L_K = Π_K L`,
for instance [`one_sided_resolvent_bound`](@ref), not the resolvent of the matrix `A_K` alone.
`α` is evaluated rounding up.
"""
function resolvent_bridge_condition(resolvent_LK::Real, truncation_error::Real)
    α = _up() do
        _bf(truncation_error) * _bf(resolvent_LK)
    end
    return α < 1.0, α
end

"""
    certified_resolvent_bound(resolvent_LK::Real, truncation_error::Real) -> (bound, ok)

If `α = ε_K ‖(zI − L_K)⁻¹‖ < 1`, then
``\\|(zI - L)^{-1}\\| \\le \\|(zI - L_K)^{-1}\\| / (1 - \\alpha)`` (Neumann series on
``zI - L = (zI - L_K)(I - (zI - L_K)^{-1}(L - L_K))``). `resolvent_LK` as in
[`resolvent_bridge_condition`](@ref); evaluated with directed rounding.
"""
function certified_resolvent_bound(resolvent_LK::Real, truncation_error::Real)
    is_valid, α = resolvent_bridge_condition(resolvent_LK, truncation_error)
    is_valid || return Inf, false
    den = _down() do
        1 - _bf(α)
    end
    den > 0 || return Inf, false
    return _up(() -> _bf(resolvent_LK) / _bf(den)), true
end

# ============================================================================
# Eigenvalue Inclusion
# ============================================================================

"""
    eigenvalue_inclusion_radius(λ_approx::Number, resolvent_on_circle::Real,
                                 circle_radius::Real, truncation_error::Real)

Compute the eigenvalue inclusion radius using the resolvent bridge.

If Γ is a circle of radius r around λ_approx, and the small-gain condition
`α = ε_K · sup_{z∈Γ} ‖(zI − L_K)⁻¹‖ < 1` is satisfied, then Γ ⊂ ρ(L_r).
By the maximum principle, L_r has exactly one eigenvalue inside Γ.

# Arguments
- `λ_approx`: Approximate eigenvalue from discretization
- `resolvent_on_circle`: bound on ‖(zI - L_K)⁻¹‖ on Γ for L_K = Π_K L (see [`one_sided_resolvent_bound`](@ref))
- `circle_radius`: Radius r of the circle Γ
- `truncation_error`: ε_K

# Returns
- `(radius::Float64, is_certified::Bool)`
"""
function eigenvalue_inclusion_radius(::Number, resolvent_on_circle::Real,
                                      circle_radius::Real, truncation_error::Real)
    is_valid, _ = resolvent_bridge_condition(resolvent_on_circle, truncation_error)
    if !is_valid
        return Inf, false
    end
    # The eigenvalue is inside Γ, so inclusion radius ≤ circle_radius
    return Float64(circle_radius), true
end

"""
    verify_spectral_gap(certification_result, contour_center::Number, contour_radius::Real;
                        N::Int=1000)

Verify that a contour lies in the resolvent set of the infinite-dimensional operator.

Uses the resolvent bridge: if `ε_K · sup_{z∈Γ} N(z) < 1`, with `N(z)` the
[`one_sided_resolvent_bound`](@ref) built from `‖R_{A_k}(z)‖`, then Γ ⊂ ρ(L_r).

# Arguments
- `certification_result`: Result from `run_certification` containing resolvent bounds
- `contour_center`, `contour_radius`: the circle; `|z| ≥ |center| − radius` on it enters the
  one-sided resolvent bound
- `N`: Splitting parameter for C₂ computation
- `B_norm`: upper bound on ‖Π_K L (I − Π_K)‖, by default β_K ([`compute_beta_K`](@ref))

# Returns
- `(is_gap::Bool, gap_margin::Float64)` where gap_margin = 1 - α
"""
function verify_spectral_gap(certification_result, contour_center::Number,
                              contour_radius::Real; N::Int=1000,
                              B_norm::Union{Nothing,Real}=nothing)
    resolvent_Ak = certification_result.resolvent_original
    K = size(certification_result.schur.T, 1) - 1
    ε_K = _arb_to_float64_upper(compute_Δ(K; N=N))
    B_norm === nothing && (B_norm = _arb_to_float64_upper(compute_beta_K(K; N=N)))
    zmin = _down(() -> abs(_bf(real(contour_center)) + im * _bf(imag(contour_center))) - _bf(contour_radius))
    resolvent_LK = one_sided_resolvent_bound(resolvent_Ak, B_norm, zmin)
    is_valid, α = resolvent_bridge_condition(resolvent_LK, ε_K)
    return is_valid, 1.0 - α
end

# ============================================================================
# Projector Approximation
# ============================================================================

"""
    projector_approximation_error(contour_length::Real, resolvent_on_contour::Real,
                                   truncation_error::Real)

Bound the spectral projector approximation error (Equation proj-diff in reference).

```math
\\|P_{L_r}(\\Gamma) - P_{L_K}(\\Gamma)\\|_{(r)}
\\leq \\frac{|\\Gamma|}{2\\pi} \\sup_{z\\in\\Gamma}
\\frac{\\|R_{L_K}(z)\\|_{(r)}^2 \\varepsilon_K}{1 - \\varepsilon_K \\|R_{L_K}(z)\\|_{(r)}}
```

# Arguments
- `contour_length`: |Γ| = 2πr for a circle of radius r
- `resolvent_on_contour`: bound on sup_{z∈Γ} ‖(zI − L_K)⁻¹‖ for L_K = Π_K L ([`one_sided_resolvent_bound`](@ref)); applied to `1` (which lies in Ran Π_K), P_{L_K} agrees with the spectral projector of A_K
- `truncation_error`: ε_K

# Returns
- `(error_bound::Float64, is_valid::Bool)`
"""
function projector_approximation_error(contour_length::Real, resolvent_on_contour::Real,
                                        truncation_error::Real)
    is_valid, α = resolvent_bridge_condition(resolvent_on_contour, truncation_error)
    if !is_valid
        return Inf, false
    end

    den = _down(() -> 1 - _bf(α))
    den > 0 || return Inf, false
    error_bound = _up() do
        twopi_lo = setrounding(BigFloat, RoundDown) do
            2 * BigFloat(π)
        end
        _bf(contour_length) / twopi_lo * _bf(resolvent_on_contour)^2 * _bf(truncation_error) / _bf(den)
    end
    return error_bound, true
end

# ============================================================================
# Newton-Kantorovich Error Bounds (Single-Space Framework)
# ============================================================================

"""
    newton_kantorovich_error(resolvent_Ak::Real, left_eigenvector_norm::Real,
                              right_eigenvector_norm::Real, truncation_error::Real;
                              kappa::Real=0.0)

Compute Newton-Kantorovich error bound for eigenvalue/eigenvector (Section 8).

All norms are in the same H²(D_r) space (same-space normalization ‖v‖_{(r)} = 1).

The bound is:
```math
\\|(\\lambda_A, v_A) - (\\lambda, v)\\|
\\leq \\frac{\\|DF_{A_k}^{-1}\\|_{(r)}}{1-\\kappa} \\|A_k - L_r\\|_{(r)}
```

where ‖DF_{A_k}⁻¹‖ ≤ max{‖u_A‖_{(r)} + ‖S_A‖_{(r)}, ‖v_A‖_{(r)}} and
‖S_A‖_{(r)} ≤ sup_{z∈Γ} ‖R_{A_k}(z)‖_{(r)}.

# Arguments
- `resolvent_Ak`: Resolvent bound (gives ‖S_A‖)
- `left_eigenvector_norm`: ‖u_A‖_{(r)} in H²(D_r)
- `right_eigenvector_norm`: ‖v_A‖_{(r)} in H²(D_r)
- `truncation_error`: ε_K = ‖A_k - L_r‖_{(r)}
- `kappa`: Contraction constant (default 0 for first-order bound)

# Returns
- `(eigenvalue_error, eigenvector_error, total_error)`
"""
function newton_kantorovich_error(resolvent_Ak::Real, left_eigenvector_norm::Real,
                                   right_eigenvector_norm::Real, truncation_error::Real;
                                   kappa::Real=0.0)
    # Bound on ‖DF_{A_k}⁻¹‖_{(r)}
    DF_inv_bound = max(
        left_eigenvector_norm + resolvent_Ak,
        right_eigenvector_norm
    )

    # NK error bound (with same-space normalization ‖v‖_{(r)} = 1)
    total_error = (DF_inv_bound / (1.0 - kappa)) * truncation_error

    # The error is in product norm: |Δλ| + ‖Δv‖_{(r)}
    # We can bound each component by the total
    eigenvalue_error = total_error
    eigenvector_error = total_error

    return Float64(eigenvalue_error), Float64(eigenvector_error), Float64(total_error)
end

# ============================================================================
# Main Certification Function
# ============================================================================

"""
    certify_eigenvalue_lift(finite_dim_result::GKWEigenCertificationResult,
                            certification_data, cluster_idx::Int;
                            r::Real=1.0, N::Int=1000)

Certify that a finite-dimensional eigenvalue corresponds to a true eigenvalue
of the infinite-dimensional GKW operator L_r : H²(D_r) → H²(D_r).

Combines the block Schur decomposition with the resolvent bridge to provide
rigorous error bounds on eigenvalues and eigenvectors.

# Arguments
- `finite_dim_result`: Result from `certify_gkw_eigenspaces`
- `certification_data`: Result from `run_certification` containing resolvent bounds
- `cluster_idx`: Which eigenvalue cluster to certify (1-indexed)
- `r`: Hardy space radius (1.0 or 1.5)
- `N`: Splitting parameter for C₂ computation

# Returns
`InfiniteDimCertificationResult` with rigorous error bounds.

# Example
```julia
using GKWExperiments, ArbNumerics

s = ArbComplex(1.0)  # Classical GKW
finite_result = certify_gkw_eigenspaces(s; K=32)

# Get eigenvalue from VBD
cluster = finite_result.block_schur.clusters[1]
λ_approx = finite_result.block_schur.vbd_result.eigenvalues[cluster[1]]

# Run resolvent certification around this eigenvalue
A = finite_result.gkw_matrix
circle = CertificationCircle(mid(λ_approx), 0.01; samples=128)
cert_data = run_certification(A, circle)

# Combine for infinite-dimensional certification
inf_result = certify_eigenvalue_lift(finite_result, cert_data, 1)
```
"""
function certify_eigenvalue_lift(finite_dim_result::GKWEigenCertificationResult,
                                  certification_data, cluster_idx::Int;
                                  r::Real=1.0, N::Int=1000,
                                  B_norm::Union{Nothing,Real}=nothing)
    # Extract dimensions
    K = finite_dim_result.discretization_size - 1

    # Compute C₂ and truncation error
    C2 = _arb_to_float64_upper(compute_C2(N))
    ε_K = _arb_to_float64_upper(compute_Δ(K; N=N))

    # Get eigenvalue from VBD result
    vbd = finite_dim_result.block_schur.vbd_result
    clusters = finite_dim_result.block_schur.clusters

    1 <= cluster_idx <= length(clusters) ||
        throw(BoundsError("cluster_idx $cluster_idx out of range 1:$(length(clusters))"))

    cluster = clusters[cluster_idx]
    λ_ball = vbd.cluster_intervals[cluster[1]]
    λ_approx = BallArithmetic.mid(λ_ball)

    # Get resolvent bound from certification
    resolvent_Ak = certification_data.resolvent_original
    circle_radius = certification_data.circle.radius
    circle_center = certification_data.circle.center
    B_norm === nothing && (B_norm = _arb_to_float64_upper(compute_beta_K(K; N=N)))
    zmin = _down(() -> abs(_bf(real(circle_center)) + im * _bf(imag(circle_center))) - _bf(circle_radius))
    resolvent_LK = one_sided_resolvent_bound(resolvent_Ak, B_norm, zmin)

    # Check small-gain condition on the one-sided truncation
    is_valid, α = resolvent_bridge_condition(resolvent_LK, ε_K)

    if !is_valid
        # Certification failed - return result indicating this
        return InfiniteDimCertificationResult(
            λ_approx,
            Inf,
            Ball(λ_approx, Inf),
            Inf,
            ε_K,
            Inf,
            α,
            false,
            K + 1,
            Float64(r),
            C2
        )
    end

    # Certified resolvent bound
    resolvent_Lr, _ = certified_resolvent_bound(resolvent_LK, ε_K)

    # Eigenvalue inclusion: eigenvalue is within the circle radius
    eigenvalue_radius = circle_radius

    # Newton-Kantorovich error (assumes unit norm eigenvectors in H²(D_r))
    eigenvalue_error, eigenvector_error, _ = newton_kantorovich_error(
        resolvent_LK, 1.0, 1.0, ε_K
    )

    # Use the tighter of the two bounds
    final_eigenvalue_radius = min(eigenvalue_radius, eigenvalue_error)

    eigenvalue_ball = Ball(λ_approx, final_eigenvalue_radius)

    return InfiniteDimCertificationResult(
        λ_approx,
        final_eigenvalue_radius,
        eigenvalue_ball,
        eigenvector_error,
        ε_K,
        resolvent_Lr,
        α,
        true,
        K + 1,
        Float64(r),
        C2
    )
end

"""
    certify_eigenvalue_simple(A::BallMatrix, λ_approx::ComplexF64, circle_radius::Real;
                               K::Int, r::Real=1.0, N::Int=1000, samples::Int=128)

Simplified interface for eigenvalue certification without pre-computed results.

Runs the resolvent certification and returns the infinite-dimensional bound.

# Arguments
- `A`: GKW discretization matrix as BallMatrix
- `λ_approx`: Approximate eigenvalue to certify
- `circle_radius`: Radius of certification contour
- `K`: Discretization order (matrix size is K+1)
- `r`: Hardy space radius
- `N`: Splitting parameter for C₂
- `samples`: Number of samples on certification circle

# Returns
`InfiniteDimCertificationResult` with rigorous bounds.
"""
function certify_eigenvalue_simple(A::BallMatrix, λ_approx::ComplexF64, circle_radius::Real;
                                    K::Int, r::Real=1.0, N::Int=1000, samples::Int=128,
                                    B_norm::Real=_arb_to_float64_upper(compute_beta_K(K; N=N)))
    # Run resolvent certification
    circle = CertificationCircle(λ_approx, circle_radius; samples=samples)
    cert_data = run_certification(A, circle)

    # Compute bounds
    C2 = _arb_to_float64_upper(compute_C2(N))
    ε_K = _arb_to_float64_upper(compute_Δ(K; N=N))

    resolvent_Ak = cert_data.resolvent_original
    zmin = _down(() -> abs(_bf(real(λ_approx)) + im * _bf(imag(λ_approx))) - _bf(circle_radius))
    resolvent_LK = one_sided_resolvent_bound(resolvent_Ak, B_norm, zmin)
    is_valid, α = resolvent_bridge_condition(resolvent_LK, ε_K)

    if !is_valid
        return InfiniteDimCertificationResult(
            λ_approx, Inf, Ball(λ_approx, Inf), Inf,
            ε_K, Inf, α, false, K + 1, Float64(r), C2
        )
    end

    resolvent_Lr, _ = certified_resolvent_bound(resolvent_LK, ε_K)
    eigenvalue_error, eigenvector_error, _ = newton_kantorovich_error(
        resolvent_LK, 1.0, 1.0, ε_K
    )

    final_radius = min(circle_radius, eigenvalue_error)

    return InfiniteDimCertificationResult(
        λ_approx, final_radius, Ball(λ_approx, final_radius), eigenvector_error,
        ε_K, resolvent_Lr, α, true, K + 1, Float64(r), C2
    )
end

# ============================================================================
# BigFloat ordschur utilities
# ============================================================================

"""
    _swap_schur_1x1!(T, Q, k)

Swap adjacent eigenvalues at positions k and k+1 in the Schur form using
a Givens rotation. Modifies T and Q in place.
"""
function _swap_schur_1x1!(T::AbstractMatrix, Q::AbstractMatrix, k::Int)
    nn = size(T, 1)
    a, b, c = T[k, k], T[k+1, k+1], T[k, k+1]
    x = (b - a) / c    # CORRECT formula (not c/(b-a))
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

"""
    _bigfloat_ordschur_block(T, Q, select_indices)

Reorder a Schur decomposition so that eigenvalues at `select_indices` are moved
to the top-left block. Returns `(T_ord, Q_ord, k)` where `k = length(select_indices)`
and `T_ord[1:k,1:k]` contains the selected eigenvalues.

Works for BigFloat (LAPACK ordschur is Float64 only).
"""
function _bigfloat_ordschur_block(T, Q, select_indices::AbstractVector{<:Integer})
    T_ord, Q_ord = copy(T), copy(Q)
    n = size(T, 1)

    # Track where each original index has moved
    current_pos = collect(1:n)

    for (dest, orig_idx) in enumerate(select_indices)
        # Find current position of the eigenvalue originally at orig_idx
        src = findfirst(==(orig_idx), current_pos)
        # Bubble it up to position dest
        for k in (src - 1):-1:dest
            _swap_schur_1x1!(T_ord, Q_ord, k)
            current_pos[k], current_pos[k+1] = current_pos[k+1], current_pos[k]
        end
    end

    # Clean lower triangular
    for i in 2:n, j in 1:i-1
        T_ord[i, j] = zero(eltype(T_ord))
    end

    return T_ord, Q_ord, length(select_indices)
end

"""
    _bigfloat_to_float64_upper(x::BigFloat) → Float64

Convert a BigFloat to Float64 with rigorous upper bound (nextfloat if needed).
"""
function _bigfloat_to_float64_upper(x::BigFloat)
    f = Float64(x)
    if BigFloat(f) < x
        f = nextfloat(f)
    end
    return f
end

"""
    _ball_to_float64_upper(x) → Float64

Extract a rigorous Float64 upper bound from a Ball (any precision) or scalar.
"""
_ball_to_float64_upper(x::Float64) = x
_ball_to_float64_upper(x::BigFloat) = _bigfloat_to_float64_upper(x)
function _ball_to_float64_upper(x)
    # For Ball types: upper bound = |mid| + rad
    m = abs(BallArithmetic.mid(x))
    r = BallArithmetic.rad(x)
    return _bigfloat_to_float64_upper(BigFloat(m) + BigFloat(r))
end

# ============================================================================
# Direct Ordschur Resolvent Certification (no polynomial)
# ============================================================================

"""
    OrdschurDirectResult

Result of direct resolvent certification using block Schur structure.

The block triangular inversion formula gives a rigorous resolvent bound:

    (zI - T)⁻¹ = [(zI-T₁₁)⁻¹    (zI-T₁₁)⁻¹ T₁₂ (zI-T₂₂)⁻¹]
                  [0               (zI-T₂₂)⁻¹                  ]

So ‖(zI-T)⁻¹‖₂ ≤ 1/σ₁₁ · (1 + ‖T₁₂‖/σ₂₂) + 1/σ₂₂

where σ₁₁ = σ_min(zI-T₁₁), σ₂₂ = σ_min(zI-T₂₂).
"""
struct OrdschurDirectResult
    eigenvalue_center::ComplexF64
    eigenvalue_radius::Float64
    eigenvalue_ball::Ball{Float64, ComplexF64}
    circle_radius::Float64
    circle_samples::Int
    resolvent_Mr::Float64            # max ‖(zI-A_K)⁻¹‖ on circle
    max_resolvent_T11::Float64       # max 1/σ_min(zI-T₁₁)
    max_resolvent_T22::Float64       # max 1/σ_min(zI-T₂₂)
    T12_norm::Float64                # ‖T₁₂‖_F
    small_gain_factor::Float64       # α = ε_K · M_r
    is_certified::Bool
    truncation_error::Float64        # ε_K
    discretization_size::Int         # K+1
    hardy_space_radius::Float64
    ordschur_block_size::Int         # k (size of T₁₁)
    certification_method::Symbol     # :ordschur_direct
    timing::Float64
end

function Base.show(io::IO, r::OrdschurDirectResult)
    println(io, "Ordschur Direct Certification Result")
    println(io, "====================================")
    println(io, "Eigenvalue: $(r.eigenvalue_center) ± $(r.eigenvalue_radius)")
    println(io, "Certified: $(r.is_certified)")
    println(io, "Method: $(r.certification_method)")
    println(io, "")
    println(io, "Circle radius: $(r.circle_radius)")
    println(io, "Circle samples: $(r.circle_samples)")
    println(io, "Max resolvent T₁₁: $(r.max_resolvent_T11)")
    println(io, "Max resolvent T₂₂: $(r.max_resolvent_T22)")
    println(io, "‖T₁₂‖_F: $(r.T12_norm)")
    println(io, "Resolvent M_r: $(r.resolvent_Mr)")
    println(io, "Small-gain α: $(r.small_gain_factor)")
    println(io, "ε_K: $(r.truncation_error)")
    println(io, "ordschur block: $(r.ordschur_block_size) / $(r.discretization_size)")
    println(io, "Timing: $(round(r.timing, digits=2))s")
end

"""
    certify_eigenvalue_ordschur_direct(A_f64::BallMatrix, lambda_tgt::Number,
                                       ordschur_indices::AbstractVector{<:Integer};
                                       K::Int, r::Real=1.0, N::Int=5000,
                                       circle_radius::Real=0.0,
                                       circle_samples::Int=256,
                                       schur_data_bf=nothing)

Certify an eigenvalue via direct resolvent bound using block Schur structure.

Unlike polynomial deflation, this works in the ORIGINAL λ-space. No polynomial,
no rescaling, no back-mapping. The circle is directly around `lambda_tgt`.

# Why this works
After ordschur, T = [T₁₁ T₁₂; 0 T₂₂] where T₁₁ contains the large eigenvalues
(already certified) and T₂₂ contains small eigenvalues including the target.
Both blocks are well-conditioned for svdbox:
- T₁₁ entries O(1), σ_min(zI-T₁₁) ≥ |λ_tgt| (distance from z≈λ_tgt to T₁₁ spectrum)
- T₂₂ entries O(|λ_{k+1}|), σ_min(zI-T₂₂) controlled by eigenvalue separation

The block triangular resolvent formula gives a rigorous bound WITHOUT needing
to invert or factorize the full matrix.

# Arguments
- `A_f64`: Float64 GKW discretization matrix as BallMatrix
- `lambda_tgt`: target eigenvalue to certify
- `ordschur_indices`: indices (in magnitude-sorted order) of eigenvalues to move to T₁₁
  (should include all eigenvalues larger than `lambda_tgt`)
- `K`: discretization order (matrix is (K+1)×(K+1))
- `r`: Hardy space radius (default 1.0)
- `N`: splitting parameter for C₂ computation
- `circle_radius`: radius of certification circle around `lambda_tgt`;
  if 0 (default), auto-set to half the distance to nearest eigenvalue
- `circle_samples`: number of samples on circle
- `schur_data_bf`: pre-computed BigFloat Schur data (5-tuple from `compute_schur_and_error`);
  if `nothing`, computed from `A_f64`

# Returns
[`OrdschurDirectResult`](@ref)
"""
function certify_eigenvalue_ordschur_direct(A_f64::BallMatrix, lambda_tgt::Number,
                                            ordschur_indices::AbstractVector{<:Integer};
                                            K::Int, r::Real=1.0, N::Int=5000,
                                            circle_radius::Real=0.0,
                                            circle_samples::Int=256,
                                            schur_data_bf=nothing,
                                            B_norm::Real=_arb_to_float64_upper(compute_beta_K(K; N=N)))
    t0 = time()
    λ_tgt = ComplexF64(lambda_tgt)

    # Step 1: BigFloat Schur decomposition
    if schur_data_bf === nothing
        A_bf = float64_ball_to_bigfloat_ball(A_f64)
        schur_data_bf = compute_schur_and_error(A_bf)
    end
    S_bf, _, _, norm_Z_bf, norm_Z_inv_bf = schur_data_bf

    # Sort eigenvalues by magnitude
    T_bf_diag = diag(S_bf.T)
    sorted_idx = sortperm(abs.(T_bf_diag), rev=true)
    sorted_eigs = T_bf_diag[sorted_idx]

    # Step 2: ordschur — move large eigenvalues to T₁₁
    schur_ords_indices = sorted_idx[ordschur_indices]
    T_ord, _, k_block = _bigfloat_ordschur_block(S_bf.T, S_bf.Z, schur_ords_indices)

    n_full = size(T_ord, 1)
    m_block = n_full - k_block  # size of T₂₂

    # Step 3: Extract blocks and convert to Float64 BallMatrix
    # T₁₁ (k×k), T₁₂ (k×m), T₂₂ (m×m)
    T11_bf = T_ord[1:k_block, 1:k_block]
    T12_bf = T_ord[1:k_block, k_block+1:end]
    T22_bf = T_ord[k_block+1:end, k_block+1:end]

    # T₂₂ converts to Float64 BallMatrix for fast svdbox (small entries, well-conditioned).
    T22_f64 = bigfloat_ball_to_float64_ball(BallMatrix(T22_bf))

    # ‖T₁₂‖_F (rigorous upper bound via BigFloat → Float64)
    T12_bf_abs = abs.(T12_bf)
    T12_norm_bf = sqrt(sum(T12_bf_abs .^ 2))
    T12_norm = _bigfloat_to_float64_upper(T12_norm_bf)

    @info "ordschur direct" k_block m_block T12_norm

    # Step 4: Auto-set circle radius if needed
    # Find nearest eigenvalue to λ_tgt (excluding itself)
    λ_tgt_bf = BigFloat(real(λ_tgt))
    if circle_radius <= 0
        # Find target in sorted list
        tgt_idx_in_sorted = findfirst(i -> abs(real(sorted_eigs[i]) - λ_tgt_bf) < BigFloat(1e-30), 1:n_full)
        min_dist = BigFloat(Inf)
        for i in 1:n_full
            i == tgt_idx_in_sorted && continue
            d = abs(sorted_eigs[i] - λ_tgt_bf)
            min_dist = min(min_dist, d)
        end
        circle_radius = Float64(min_dist) / 2.0
        @info "auto circle radius" Float64(min_dist) circle_radius
    end
    circle_radius_f64 = Float64(circle_radius)

    # Step 5: Certify resolvent on circle around λ_tgt
    norm_Z_f64 = _ball_to_float64_upper(norm_Z_bf)
    norm_Z_inv_f64 = _ball_to_float64_upper(norm_Z_inv_bf)

    # T₁₁: compute σ_min(z₀I - T₁₁) once at circle center, then propagate via Weyl.
    # Since all T₁₁ eigenvalues are far from λ_tgt (distance ≫ circle_radius),
    # Weyl's perturbation gives: σ_min(zI-T₁₁) ≥ σ_min(z₀I-T₁₁) - |z-z₀|
    # where z₀ = λ_tgt and |z-z₀| = circle_radius on the circle.
    #
    # Use GenericLinearAlgebra's native BigFloat SVD (not Ogita refinement which
    # uses Float64 seed and fails at condition number > ~10¹⁵). The native SVD
    # computes directly in BigFloat, achieving residuals ~10⁻⁷⁴.
    z0_bf = Complex{BigFloat}(λ_tgt_bf, zero(BigFloat))
    zI_T11_center = z0_bf * I - Complex{BigFloat}.(T11_bf)
    zI_T11_ball = BallMatrix(zI_T11_center)

    # Native BigFloat SVD via GenericLinearAlgebra, then Miyajima certification
    svdA = svd(zI_T11_center)  # dispatches to GenericLinearAlgebra for BigFloat
    sv11_result = BallArithmetic.certify_svd(
        zI_T11_ball, svdA, BallArithmetic.MiyajimaM1(); apply_vbd=true)
    sv11_center = sv11_result.singular_values
    σ11_center_ball = sv11_center[end]
    σ11_center_lower_bf = BallArithmetic.mid(σ11_center_ball) - BallArithmetic.rad(σ11_center_ball)
    σ11_center_lower = max(Float64(σ11_center_lower_bf), 0.0)
    t11_method = :svd_gla

    # Propagate to circle: σ_min(zI-T₁₁) ≥ σ_min(z₀I-T₁₁) - ρ
    σ11_on_circle = σ11_center_lower - circle_radius_f64
    @info "T₁₁ bound" t11_method σ11_center_lower σ11_on_circle circle_radius_f64

    if σ11_on_circle <= 0
        @warn "σ_min(zI-T₁₁) bound ≤ 0: eigenvalue too close to T₁₁ spectrum" σ11_center_lower circle_radius_f64
        max_resolvent = Inf
        max_res_T11 = Inf
        max_res_T22 = 0.0
    else
        # 1/σ₁₁ is constant (upper bound) across the circle
        r11 = setrounding(Float64, RoundUp) do
            1.0 / σ11_on_circle
        end
        max_res_T11 = r11

        # T₂₂: scan circle with Float64 svdbox + Weyl inter-sample correction
        d_max = setrounding(Float64, RoundUp) do
            2.0 * circle_radius_f64 * sin(π / (2 * circle_samples))
        end

        max_res_T22 = 0.0
        max_resolvent = 0.0

        for s in 0:(circle_samples - 1)
            θ = 2π * s / circle_samples
            z_f64 = ComplexF64(real(λ_tgt) + circle_radius_f64 * cos(θ),
                               imag(λ_tgt) + circle_radius_f64 * sin(θ))

            sv22 = svdbox(T22_f64 - z_f64 * I)
            σ22_ball = sv22[end]
            σ22_at_sample = max(Float64(BallArithmetic.mid(σ22_ball)) -
                                Float64(BallArithmetic.rad(σ22_ball)), 0.0)

            # Weyl correction for inter-sample coverage
            σ22_lower = σ22_at_sample - d_max

            if σ22_lower <= 0
                @warn "σ_min(zI-T₂₂) ≤ 0 after Weyl correction at s=$s" σ22_at_sample d_max
                max_resolvent = Inf
                break
            end

            # Block formula: ‖(zI-T)⁻¹‖ ≤ 1/σ₁₁·(1 + ‖T₁₂‖/σ₂₂) + 1/σ₂₂
            res_z = setrounding(Float64, RoundUp) do
                inv_σ22 = 1.0 / σ22_lower
                r11 * (1.0 + T12_norm * inv_σ22) + inv_σ22
            end

            r22 = setrounding(Float64, RoundUp) do
                1.0 / σ22_lower
            end

            max_res_T22 = max(max_res_T22, r22)
            max_resolvent = max(max_resolvent, res_z)
        end
    end

    # Step 6: Schur similarity bridge
    resolvent_Mr = setrounding(Float64, RoundUp) do
        norm_Z_f64 * max_resolvent * norm_Z_inv_f64
    end

    # Step 7: Small-gain check
    ε_K = _arb_to_float64_upper(compute_Δ(K; N=N))
    # one-sided truncation L_K = Π_K L: resolvent bound N(z) from that of A_K (lem:one-sided-resolvent)
    zmin = _down(() -> abs(_bf(real(λ_tgt)) + im * _bf(imag(λ_tgt))) - _bf(circle_radius_f64))
    resolvent_LK = one_sided_resolvent_bound(resolvent_Mr, B_norm, zmin)
    _, α = resolvent_bridge_condition(resolvent_LK, ε_K)
    is_certified = α < 1.0

    # Eigenvalue radius = circle radius (direct, no backmap needed)
    λ_radius = is_certified ? circle_radius_f64 : Inf

    timing = time() - t0

    return OrdschurDirectResult(
        λ_tgt, λ_radius, Ball(λ_tgt, λ_radius),
        circle_radius_f64, circle_samples,
        resolvent_Mr, max_res_T11, max_res_T22, T12_norm,
        α, is_certified, ε_K, K + 1, Float64(r),
        k_block, :ordschur_direct, timing
    )
end

"""
    certify_eigenvalue_schur_direct(A_f64::BallMatrix, schur_position::Int;
                                    K::Int, r::Real=1.0, N::Int=5000,
                                    circle_radius::Real=0.0,
                                    circle_samples::Int=256,
                                    schur_data_bf=nothing)

Certify an eigenvalue via direct resolvent bound using the **natural Schur order**.

This is the rigorous version of `certify_eigenvalue_ordschur_direct`: it avoids ordschur
entirely, using the fact that GenericSchur.jl sorts eigenvalues by magnitude on the
diagonal (position 1 = largest). The block split at position `p = schur_position` gives:
- T₁₁ = T[1:p-1, 1:p-1]  (large eigenvalues, well-separated from target)
- T₁₂ = T[1:p-1, p:end]   (coupling block)
- T₂₂ = T[p:end, p:end]   (target + smaller eigenvalues)

Since no ordschur is performed, the Schur error bounds (‖Q‖, ‖Q⁻¹‖, ‖E‖) from
`compute_schur_and_error` apply directly — no untracked Givens rotation rounding.

The resolvent bound on the certification circle uses:
1. BigFloat SVD (GenericLinearAlgebra) for σ_min(z₀I-T₁₁) at circle center
2. Weyl propagation: σ_min(zI-T₁₁) ≥ σ_min(z₀I-T₁₁) - ρ  for all z on circle
3. Float64 svdbox for σ_min(zI-T₂₂) at each sample point
4. Block triangular formula: ‖(zI-T)⁻¹‖ ≤ 1/σ₁₁·(1+‖T₁₂‖/σ₂₂) + 1/σ₂₂

# Arguments
- `A_f64`: Float64 GKW discretization matrix as BallMatrix
- `schur_position`: position of target eigenvalue on Schur diagonal (1-indexed).
  The eigenvalue at `diag(T)[schur_position]` is the target; positions 1:p-1 form T₁₁.
- `K`: discretization order (matrix is (K+1)×(K+1))
- `r`: Hardy space radius (default 1.0)
- `N`: splitting parameter for ε_K computation
- `circle_radius`: certification circle radius around the target eigenvalue;
  if 0, auto-set to half the distance to nearest eigenvalue
- `circle_samples`: number of sample points on circle
- `schur_data_bf`: pre-computed BigFloat Schur data (5-tuple from `compute_schur_and_error`)

# Returns
[`OrdschurDirectResult`](@ref) with `certification_method = :schur_direct`
"""
function certify_eigenvalue_schur_direct(A_f64::BallMatrix, schur_position::Int;
                                          K::Int, r::Real=1.0, N::Int=5000,
                                          circle_radius::Real=0.0,
                                          circle_samples::Int=256,
                                          schur_data_bf=nothing,
                                          B_norm::Real=_arb_to_float64_upper(compute_beta_K(K; N=N)))
    t0 = time()

    # Step 1: BigFloat Schur decomposition
    if schur_data_bf === nothing
        A_bf = float64_ball_to_bigfloat_ball(A_f64)
        schur_data_bf = compute_schur_and_error(A_bf)
    end
    S_bf, _, _, norm_Z_bf, norm_Z_inv_bf = schur_data_bf

    T_bf = S_bf.T
    n_full = size(T_bf, 1)
    p = schur_position
    @assert 1 <= p <= n_full "schur_position $p out of range 1:$n_full"

    # Target eigenvalue from Schur diagonal
    T_diag = diag(T_bf)
    λ_tgt_bf = real(T_diag[p])
    λ_tgt = ComplexF64(λ_tgt_bf)

    # Verify ordering: eigenvalues 1:p-1 must all be larger in magnitude
    λ_tgt_abs = abs(T_diag[p])
    for i in 1:p-1
        if abs(T_diag[i]) < λ_tgt_abs
            error("Schur diagonal not sorted by magnitude: " *
                  "|T[$i,$i]| = $(Float64(abs(T_diag[i]))) < |T[$p,$p]| = $(Float64(λ_tgt_abs)). " *
                  "Natural Schur ordering assumption failed.")
        end
    end

    # Step 2: Extract blocks directly from natural Schur order (no ordschur!)
    k_block = p - 1
    m_block = n_full - k_block

    if k_block == 0
        # Target is the largest eigenvalue — no T₁₁ block
        T11_bf = zeros(BigFloat, 0, 0)
        T12_bf = zeros(BigFloat, 0, m_block)
        T22_bf = T_bf
    else
        T11_bf = T_bf[1:k_block, 1:k_block]
        T12_bf = T_bf[1:k_block, p:end]
        T22_bf = T_bf[p:end, p:end]
    end

    # T₂₂ → Float64 BallMatrix for fast svdbox
    T22_f64 = bigfloat_ball_to_float64_ball(BallMatrix(T22_bf))

    # ‖T₁₂‖_F (rigorous upper bound)
    if k_block > 0
        T12_bf_abs = abs.(T12_bf)
        T12_norm_bf = sqrt(sum(T12_bf_abs .^ 2))
        T12_norm = _bigfloat_to_float64_upper(T12_norm_bf)
    else
        T12_norm = 0.0
    end

    @info "schur direct (no ordschur)" p k_block m_block T12_norm

    # Step 3: Auto-set circle radius
    if circle_radius <= 0
        min_dist = BigFloat(Inf)
        for i in 1:n_full
            i == p && continue
            d = abs(T_diag[i] - T_diag[p])
            min_dist = min(min_dist, d)
        end
        circle_radius = Float64(min_dist) / 2.0
        @info "auto circle radius" Float64(min_dist) circle_radius
    end
    circle_radius_f64 = Float64(circle_radius)

    # Step 4: Schur bridge constants (rigorous, from compute_schur_and_error)
    norm_Z_f64 = _ball_to_float64_upper(norm_Z_bf)
    norm_Z_inv_f64 = _ball_to_float64_upper(norm_Z_inv_bf)

    # Step 5: T₁₁ bound via BigFloat SVD + Weyl propagation
    if k_block > 0
        # Compute σ_min(z₀I - T₁₁) at the circle center z₀ = λ_tgt
        z0_bf = Complex{BigFloat}(λ_tgt_bf, zero(BigFloat))
        zI_T11_center = z0_bf * I - Complex{BigFloat}.(T11_bf)
        zI_T11_ball = BallMatrix(zI_T11_center)

        # Native BigFloat SVD via GenericLinearAlgebra, then Miyajima M1 certification
        svdA = svd(zI_T11_center)
        sv11_result = BallArithmetic.certify_svd(
            zI_T11_ball, svdA, BallArithmetic.MiyajimaM1(); apply_vbd=true)
        sv11_center = sv11_result.singular_values
        σ11_center_ball = sv11_center[end]
        σ11_center_lower_bf = BallArithmetic.mid(σ11_center_ball) - BallArithmetic.rad(σ11_center_ball)
        σ11_center_lower = max(Float64(σ11_center_lower_bf), 0.0)

        # Weyl propagation to circle: σ_min(zI-T₁₁) ≥ σ_min(z₀I-T₁₁) - ρ
        σ11_on_circle = σ11_center_lower - circle_radius_f64
        @info "T₁₁ bound (GenericLinearAlgebra SVD + Weyl)" σ11_center_lower σ11_on_circle circle_radius_f64
    else
        σ11_on_circle = Inf
    end

    if k_block > 0 && σ11_on_circle <= 0
        @warn "σ_min(zI-T₁₁) bound ≤ 0: target too close to T₁₁ spectrum" σ11_center_lower circle_radius_f64
        max_resolvent = Inf
        max_res_T11 = Inf
        max_res_T22 = 0.0
    else
        r11 = k_block > 0 ? setrounding(Float64, RoundUp) do; 1.0 / σ11_on_circle; end : 0.0
        max_res_T11 = r11

        # T₂₂: try CertifScripts first (adaptive arcs + Weyl), fall back to manual svdbox scan.
        max_res_T22 = Inf
        circle_T22 = CertificationCircle(λ_tgt, circle_radius_f64; samples=circle_samples)
        t22_method = :none

        cert_T22 = try
            run_certification(T22_f64, circle_T22; log_io=devnull)
        catch e
            @warn "CertifScripts threw for T₂₂" exception=(e,)
            nothing
        end

        if cert_T22 !== nothing && isfinite(cert_T22.resolvent_original)
            max_res_T22 = cert_T22.resolvent_original
            t22_method = :certifscripts
            @info "T₂₂ via CertifScripts" max_res_T22 cert_T22.minimum_singular_value
        else
            @info "CertifScripts cannot certify T₂₂, falling back to manual svdbox scan"

            # Manual svdbox scan with Weyl inter-sample correction
            d_max = setrounding(Float64, RoundUp) do
                2.0 * circle_radius_f64 * sin(π / (2 * circle_samples))
            end
            max_res_T22 = 0.0
            scan_ok = true
            for s_idx in 0:(circle_samples - 1)
                θ = 2π * s_idx / circle_samples
                z_f64 = ComplexF64(real(λ_tgt) + circle_radius_f64 * cos(θ),
                                   imag(λ_tgt) + circle_radius_f64 * sin(θ))
                sv22 = svdbox(T22_f64 - z_f64 * I)
                σ22_ball = sv22[end]
                σ22_at_sample = max(Float64(BallArithmetic.mid(σ22_ball)) -
                                    Float64(BallArithmetic.rad(σ22_ball)), 0.0)
                σ22_lower = σ22_at_sample - d_max
                if σ22_lower <= 0
                    @warn "σ_min(zI-T₂₂) ≤ 0 after Weyl correction at s=$s_idx" σ22_at_sample d_max
                    max_res_T22 = Inf
                    scan_ok = false
                    break
                end
                r22 = setrounding(Float64, RoundUp) do; 1.0 / σ22_lower; end
                max_res_T22 = max(max_res_T22, r22)
            end
            t22_method = scan_ok ? :svdbox_manual : :failed
            @info "T₂₂ via manual svdbox" max_res_T22 t22_method
        end

        # Block triangular formula (r11 is constant via Weyl, so max is at max of 1/σ₂₂):
        # max_z f(z) = r11 · (1 + T12_norm · max_res_T22) + max_res_T22
        if k_block > 0
            max_resolvent = setrounding(Float64, RoundUp) do
                r11 * (1.0 + T12_norm * max_res_T22) + max_res_T22
            end
        else
            max_resolvent = max_res_T22
        end
    end

    # Step 6: Schur similarity bridge (rigorous via compute_schur_and_error bounds)
    # Maps from Schur factor T to original matrix A_K: ||(zI-A)⁻¹|| ≤ ||Q|| · ||(zI-T)⁻¹|| · ||Q⁻¹||
    resolvent_Mr = setrounding(Float64, RoundUp) do
        norm_Z_f64 * max_resolvent * norm_Z_inv_f64
    end

    # Step 7: Small-gain check
    ε_K = _arb_to_float64_upper(compute_Δ(K; N=N))
    # one-sided truncation L_K = Π_K L: resolvent bound N(z) from that of A_K (lem:one-sided-resolvent)
    zmin = _down(() -> abs(_bf(real(λ_tgt)) + im * _bf(imag(λ_tgt))) - _bf(circle_radius_f64))
    resolvent_LK = one_sided_resolvent_bound(resolvent_Mr, B_norm, zmin)
    _, α = resolvent_bridge_condition(resolvent_LK, ε_K)
    is_certified = α < 1.0

    λ_radius = is_certified ? circle_radius_f64 : Inf
    timing = time() - t0

    return OrdschurDirectResult(
        λ_tgt, λ_radius, Ball(λ_tgt, λ_radius),
        circle_radius_f64, circle_samples,
        resolvent_Mr, max_res_T11, max_res_T22, T12_norm,
        α, is_certified, ε_K, K + 1, Float64(r),
        k_block, :schur_direct, timing
    )
end

"""
    certify_eigenvalue_schur_center_svd(A_f64::BallMatrix, schur_position::Int;
                                        K::Int, r::Real=1.0, N::Int=5000,
                                        circle_radius::Real=0.0,
                                        schur_data_bf=nothing)

Certify an eigenvalue via **ordschur-to-position-1 + single SVD at center** for T₂₂.

This is cheaper than [`certify_eigenvalue_schur_direct`](@ref) for high-index eigenvalues
because it replaces:
- the CertifScripts full circle scan for T₂₂  →  a **single** BigFloat SVD at center + Weyl
- the BigFloat SVD for T₁₁  →  the **trivial** bound R_T₁₁ = 1/r (T₁₁ = 1×1)

# Algorithm

1. `ordschur_ball` moves the target eigenvalue from position `schur_position` to position 1,
   yielding a rigorous BallMatrix enclosure of the reordered Schur form:
   - T₁₁ = 1×1 block   →  R_T₁₁ = 1 / (r - rad₁₁)  (trivial, no SVD)
   - T₁₂ = 1×(n-1) row  →  rigorous ‖T₁₂‖₂ from BallMatrix
   - T₂₂ = (n-1)×(n-1)  →  BigFloat SVD at center z₀=λ_j + Weyl propagation
2. Block triangular resolvent bound: `‖R_T‖ ≤ R_T₁₁·(1 + ‖T₁₂‖·R_T₂₂) + R_T₂₂`
3. Schur bridge: `‖R_A‖ ≤ ‖Q‖·‖R_T‖·‖Q⁻¹‖` using original `compute_schur_and_error` norms
   (valid because ordschur is a unitary transformation in exact arithmetic; Givens
   rounding errors are absorbed into the T BallMatrix radii by `ordschur_ball`).
4. Small-gain check: `α = ε_K · ‖R_A‖ < 1`.

# Arguments
- `A_f64`: Float64 GKW discretization matrix as BallMatrix
- `schur_position`: position of the target eigenvalue on the natural Schur diagonal (1-indexed)
- `K`: discretization order (matrix is (K+1)×(K+1))
- `r`: Hardy space radius (default 1.0)
- `N`: splitting parameter for ε_K computation
- `circle_radius`: certification circle radius; if 0 (default), auto-set to half-gap
- `schur_data_bf`: pre-computed BigFloat Schur data (5-tuple from `compute_schur_and_error`);
  if `nothing`, recomputed from `A_f64`

# Returns
[`OrdschurDirectResult`](@ref) with `certification_method = :schur_center_svd`
"""
function certify_eigenvalue_schur_center_svd(A_f64::BallMatrix, schur_position::Int;
                                              K::Int, r::Real=1.0, N::Int=5000,
                                              circle_radius::Real=0.0,
                                              schur_data_bf=nothing,
                                              B_norm::Real=_arb_to_float64_upper(compute_beta_K(K; N=N)))
    t0 = time()

    # Step 1: BigFloat Schur decomposition
    if schur_data_bf === nothing
        A_bf = float64_ball_to_bigfloat_ball(A_f64)
        schur_data_bf = compute_schur_and_error(A_bf)
    end
    S_bf, _, _, norm_Z_bf, norm_Z_inv_bf = schur_data_bf

    T_bf = S_bf.T
    Q_bf = S_bf.Z
    n = size(T_bf, 1)
    p = schur_position
    @assert 1 <= p <= n "schur_position $p out of range 1:$n"

    T_diag = diag(T_bf)
    λ_tgt_bf = T_diag[p]           # Complex{BigFloat}
    λ_tgt    = ComplexF64(λ_tgt_bf)

    # Step 2: Auto-set circle radius from half the spectral gap
    if circle_radius <= 0
        min_dist = BigFloat(Inf)
        for i in 1:n
            i == p && continue
            d = abs(T_diag[i] - T_diag[p])
            min_dist = min(min_dist, d)
        end
        circle_radius = Float64(min_dist) / 2.0
        @info "auto circle radius" Float64(min_dist) circle_radius
    end
    circle_radius_f64 = Float64(circle_radius)

    # Step 3: ordschur_ball — move eigenvalue at position p to position 1
    # ordschur_ball tracks all Givens rounding errors in the BallMatrix radii.
    # The original norm_Z / norm_Z_inv remain valid for the Schur bridge because
    # ordschur is unitary in exact arithmetic (norms preserved); Givens rounding
    # is absorbed into the T radii rather than the Q norms.
    select = falses(n)
    select[p] = true
    Q_ball = BallMatrix(Q_bf)   # exact BigFloat centers, zero radii
    T_ball = BallMatrix(T_bf)   # exact BigFloat centers, zero radii
    T_ord  = ordschur_ball(Q_ball, T_ball, select)
    T_ord_T = T_ord.T           # BallMatrix, rigorous enclosure of reordered Schur

    @info "schur center SVD" p n circle_radius_f64

    # Step 4: Extract T₁₂ (1×(n-1) row) and bound its spectral norm
    # For a row vector, ‖T₁₂‖₂ = ‖T₁₂‖₂ (Euclidean norm).
    # Rigorous upper bound: ‖T₁₂‖ ≤ sqrt(Σ (|mid_k| + rad_k)²)
    T_mid = mid(T_ord_T)
    T_rad = rad(T_ord_T)
    T12_entries_upper = abs.(T_mid[1, 2:n]) .+ T_rad[1, 2:n]
    T12_norm_bf = sqrt(sum(T12_entries_upper .^ 2))
    T12_norm = _bigfloat_to_float64_upper(T12_norm_bf)

    # Step 5: T₁₁ = 1×1 block. True eigenvalue satisfies |T₁₁ - λ_tgt| ≤ rad₁₁.
    # On the circle {|z - λ_tgt| = ρ}: |z - T₁₁| ≥ ρ - rad₁₁.
    rad_11  = Float64(T_rad[1, 1])  # tiny (BigFloat precision ≈ 10⁻¹⁵⁰)
    denom11 = circle_radius_f64 - rad_11
    if denom11 <= 0
        @warn "T₁₁ radius ≥ circle radius — ordschur precision insufficient" rad_11 circle_radius_f64
        return OrdschurDirectResult(
            λ_tgt, Inf, Ball(λ_tgt, Inf),
            circle_radius_f64, 1,
            Inf, Inf, Inf, T12_norm,
            Inf, false,
            _arb_to_float64_upper(compute_Δ(K; N=N)), K + 1, Float64(r),
            1, :schur_center_svd, time() - t0)
    end
    R_T11 = setrounding(Float64, RoundUp) do; 1.0 / denom11; end

    # Step 6: T₂₂ = (n-1)×(n-1) BallMatrix. Bound σ_min(T₂₂ - z₀I) at center z₀ = λ_tgt,
    # then propagate to the circle via Weyl: σ_min(zI-T₂₂) ≥ σ_min_center - ρ.
    # The BallMatrix radii from ordschur_ball are included in the Miyajima certification.
    T22_mid  = T_mid[2:n, 2:n]
    T22_rad  = T_rad[2:n, 2:n]
    T22_shift_mid = T22_mid .- λ_tgt_bf  # (T₂₂ - λ_j·I), BigFloat matrix
    T22_shift_ball = BallMatrix(T22_shift_mid, T22_rad)

    svdA = svd(T22_shift_mid)   # BigFloat SVD via GenericLinearAlgebra
    sv22_result = BallArithmetic.certify_svd(
        T22_shift_ball, svdA, BallArithmetic.MiyajimaM1(); apply_vbd=true)
    σ22_center_ball  = sv22_result.singular_values[end]
    σ22_center_lower_bf = BallArithmetic.mid(σ22_center_ball) - BallArithmetic.rad(σ22_center_ball)
    σ22_center_lower = max(Float64(σ22_center_lower_bf), 0.0)
    @info "T₂₂ center SVD" σ22_center_lower circle_radius_f64

    # Weyl propagation to circle
    σ22_on_circle = σ22_center_lower - circle_radius_f64

    if σ22_on_circle <= 0
        @warn "σ_min(T₂₂ - z₀I) - ρ ≤ 0: Weyl propagation failed" σ22_center_lower circle_radius_f64
        max_resolvent = Inf
        R_T22 = Inf
    else
        R_T22 = setrounding(Float64, RoundUp) do; 1.0 / σ22_on_circle; end

        # Block triangular resolvent formula
        max_resolvent = setrounding(Float64, RoundUp) do
            R_T11 * (1.0 + T12_norm * R_T22) + R_T22
        end
    end

    # Step 7: Schur similarity bridge
    norm_Z_f64     = _ball_to_float64_upper(norm_Z_bf)
    norm_Z_inv_f64 = _ball_to_float64_upper(norm_Z_inv_bf)
    resolvent_Mr   = setrounding(Float64, RoundUp) do
        norm_Z_f64 * max_resolvent * norm_Z_inv_f64
    end

    # Step 8: Small-gain check
    ε_K          = _arb_to_float64_upper(compute_Δ(K; N=N))
    # one-sided truncation L_K = Π_K L: resolvent bound N(z) from that of A_K (lem:one-sided-resolvent)
    zmin         = _down(() -> abs(_bf(real(λ_tgt)) + im * _bf(imag(λ_tgt))) - _bf(circle_radius_f64))
    resolvent_LK = one_sided_resolvent_bound(resolvent_Mr, B_norm, zmin)
    _, α         = resolvent_bridge_condition(resolvent_LK, ε_K)
    is_certified = α < 1.0
    λ_radius     = is_certified ? circle_radius_f64 : Inf
    timing       = time() - t0

    return OrdschurDirectResult(
        λ_tgt, λ_radius, Ball(λ_tgt, λ_radius),
        circle_radius_f64, 1,
        resolvent_Mr, R_T11, R_T22, T12_norm,
        α, is_certified, ε_K, K + 1, Float64(r),
        1, :schur_center_svd, timing
    )
end

# ============================================================================
# Two-Stage Certification Pipeline
# ============================================================================

"""
    TwoStageCertificationResult

Result of the two-stage certification pipeline for a single eigenvalue.

**Stage 1** (K_low): Resolvent certification on excluding circles proves
simplicity and bounds ‖R_{L_r}(z)‖ on the contour.

**Stage 2** (K_high): NK certification gives tight eigenpair enclosures.

**Transfer bridge**: Stage 1 resolvent + Stage 2 truncation error give
Riesz projector error bounds.

# Fields
- `eigenvalue_center`, `eigenvalue_index`: identity of the eigenvalue
- `stage1_*`: Stage 1 resolvent certification at K_low
- `stage2_*`: Stage 2 NK certification at K_high
- `transfer_*`: reverse perturbation from L_r to A_{K_high}
- `riesz_*`: Riesz projector approximation error
- `hardy_space_radius`, `C2_bound`: metadata
"""
struct TwoStageCertificationResult
    # Identity
    eigenvalue_center::ComplexF64
    eigenvalue_index::Int
    # Stage 1 (resolvent at K_low)
    stage1_K::Int
    stage1_circle_radius::Float64
    stage1_resolvent_Ak::Float64      # ‖R_{A_{K_low}}‖ on Γ
    stage1_alpha::Float64              # ε_{K_low} · N(z), N the one-sided resolvent bound
    stage1_eps_K::Float64
    stage1_M_inf::Float64              # ‖R_{L_r}‖ ≤ N / (1 - α₁)
    stage1_is_certified::Bool
    # Stage 2 (NK at K_high)
    stage2_K::Int
    stage2_eps_K::Float64
    stage2_nk_radius::Float64          # r_NK
    stage2_eigenvalue_radius::Float64
    stage2_eigenvector_radius::Float64
    stage2_is_certified::Bool
    # Transfer bridge
    transfer_resolvent_Ak_high::Float64 # ‖R_{L_{K_high}}‖ (hence ‖R_{A_{K_high}}‖) via reverse transfer
    transfer_alpha_high::Float64
    transfer_is_valid::Bool
    # Riesz projector
    riesz_projector_error::Float64      # ‖P_{L_r} - P_{L_{K_high}}‖
    riesz_contour_length::Float64       # |Γ| = 2πr
    # Metadata
    hardy_space_radius::Float64
    C2_bound::Float64
end

function Base.show(io::IO, r::TwoStageCertificationResult)
    println(io, "Two-Stage Certification Result")
    println(io, "==============================")
    println(io, "Eigenvalue $(r.eigenvalue_index): $(r.eigenvalue_center)")
    println(io, "")
    println(io, "Stage 1 (K=$(r.stage1_K), resolvent):")
    println(io, "  Circle radius: $(r.stage1_circle_radius)")
    println(io, "  ‖R_{A_K}‖: $(r.stage1_resolvent_Ak)")
    println(io, "  α₁ = ε_K · ‖R‖: $(r.stage1_alpha)")
    println(io, "  ε_K: $(r.stage1_eps_K)")
    println(io, "  M_∞ = ‖R_{L_r}‖: $(r.stage1_M_inf)")
    println(io, "  Certified: $(r.stage1_is_certified)")
    println(io, "")
    println(io, "Stage 2 (K=$(r.stage2_K), NK):")
    println(io, "  ε_K: $(r.stage2_eps_K)")
    println(io, "  NK radius: $(r.stage2_nk_radius)")
    println(io, "  Eigenvalue radius: $(r.stage2_eigenvalue_radius)")
    println(io, "  Eigenvector radius: $(r.stage2_eigenvector_radius)")
    println(io, "  Certified: $(r.stage2_is_certified)")
    println(io, "")
    println(io, "Transfer bridge:")
    println(io, "  ‖R_{L_{K_high}}‖ (reverse): $(r.transfer_resolvent_Ak_high)")
    println(io, "  α_high: $(r.transfer_alpha_high)")
    println(io, "  Valid: $(r.transfer_is_valid)")
    println(io, "")
    println(io, "Riesz projector:")
    println(io, "  ‖P_{L_r} - P_{L_{K_high}}‖: $(r.riesz_projector_error)")
    println(io, "  Contour length: $(r.riesz_contour_length)")
    println(io, "")
    println(io, "Hardy space: H²(D_{$(r.hardy_space_radius)})")
    println(io, "C₂ bound: $(r.C2_bound)")
end

"""
    reverse_transfer_resolvent_bound(M_inf::Real, eps_K_high::Real)

Reverse perturbation: given ‖R_{L_r}(z)‖ ≤ M_inf (from Stage 1), bound the resolvent of the
one-sided truncation L_K = Π_K L at a higher level K = K_high.

Since L_K = L_r − (L_r − L_K) and ‖L_r − L_K‖ ≤ ε_K (thm:one-sided-approxs), the Neumann
series gives

    ‖R_{L_K}(z)‖ ≤ M_inf / (1 - M_inf · ε_K),

and ‖R_{A_K}(z)‖ ≤ ‖R_{L_K}(z)‖ because R_{A_K}(z) is the compression of R_{L_K}(z) to
Ran Π_K (block upper triangular form of lem:one-sided-resolvent). The returned bound is
therefore the one [`projector_approximation_error_rigorous`](@ref) needs, with no N(z) factor.

All arithmetic uses directed rounding for rigorous bounds.

# Returns
- `(resolvent_Ak_high, alpha_high, is_valid)` tuple
"""
function reverse_transfer_resolvent_bound(M_inf::Real, eps_K_high::Real)
    # inputs are upper bounds: convert to Float64 rounding up, never to nearest
    M_inf = Float64(M_inf, RoundUp)
    eps_K_high = Float64(eps_K_high, RoundUp)
    # α_high = M_inf · ε_{K_high}, rigorous upper bound
    alpha_high = setrounding(Float64, RoundUp) do
        M_inf * eps_K_high
    end
    alpha_high >= 1.0 && return (Inf, alpha_high, false)

    # denominator (lower bound) = 1 - α_high
    denom = setrounding(Float64, RoundDown) do
        1.0 - alpha_high
    end
    denom <= 0.0 && return (Inf, alpha_high, false)

    # ‖R_{A_{K_high}}‖ ≤ M_inf / denom (rigorous upper bound)
    resolvent = setrounding(Float64, RoundUp) do
        M_inf / denom
    end
    return (resolvent, alpha_high, true)
end

"""
    projector_approximation_error_rigorous(contour_length::Real,
        resolvent_LK_high::Real, eps_K_high::Real)

Rigorous Riesz projector error bound with directed rounding, for the one-sided truncation
L_K = Π_K L at K = K_high:

```math
\\|P_{L_r}(\\Gamma) - P_{L_K}(\\Gamma)\\|
\\leq \\frac{|\\Gamma|}{2\\pi} \\cdot
\\frac{\\|R_{L_K}\\|^2 \\cdot \\varepsilon_K}{1 - \\varepsilon_K \\cdot \\|R_{L_K}\\|}
```

`resolvent_LK_high` must bound sup_Γ ‖R_{L_K}(z)‖: the output of
[`reverse_transfer_resolvent_bound`](@ref), or [`one_sided_resolvent_bound`](@ref) of the matrix
resolvent. Applied to a vector of Ran Π_K (such as the constant function 1), P_{L_K} agrees with
the spectral projector of A_K.

# Returns
- `(error_bound, is_valid)` tuple
"""
function projector_approximation_error_rigorous(contour_length::Real,
        resolvent_LK_high::Real, eps_K_high::Real)
    contour_length = Float64(contour_length, RoundUp)
    resolvent_Ak_high = Float64(resolvent_LK_high, RoundUp)
    eps_K_high = Float64(eps_K_high, RoundUp)
    alpha = setrounding(Float64, RoundUp) do
        eps_K_high * resolvent_Ak_high
    end
    alpha >= 1.0 && return (Inf, false)

    denom = setrounding(Float64, RoundDown) do
        1.0 - alpha
    end
    denom <= 0.0 && return (Inf, false)

    error_bound = setrounding(Float64, RoundUp) do
        (contour_length / (2.0 * π)) * resolvent_Ak_high * resolvent_Ak_high * eps_K_high / denom
    end
    return (error_bound, true)
end

end # module
