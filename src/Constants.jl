"""
    Constants

GKW-specific mathematical constants and bounds from the Hardy space framework.
Implements the operator norm bounds C₂ and truncation error Δ from the reference,
as well as H²(D_r) whitening transforms for polynomial perturbation analysis.
"""
module Constants

using ArbNumerics
using LinearAlgebra
using BallArithmetic: Ball, BallMatrix, svd_bound_L2_opnorm

import ..ArbZeta: hurwitz_zeta

export compute_C2, compute_beta_K, compute_Δ, is_certified
export h2_whiten
export _arb_to_float64_upper, _arb_to_bigfloat_upper

# ============================================================================
# GKW Operator Norm Bounds (Theorem 3.1 in reference)
# ============================================================================

"""
    compute_C2(N::Integer)

Compute the operator norm bound C₂ for the GKW transfer operator
``L: H²(D₁) → H²(D_{3/2})`` using the splitting formula from Theorem 3.1:

```math
C_2(N) = \\sum_{n=1}^{N-1} \\frac{\\sqrt{2n+1}}{(n-1/2)^2}
       + \\sqrt{2 + \\frac{2}{N-1/2}} \\cdot \\zeta(3/2, N-1/2)
```

Larger `N` gives tighter bounds (see Table 1 in reference).
"""
function compute_C2(N::Integer)
    N ≥ 1 || throw(ArgumentError("N must be ≥ 1"))
    acc = ArbComplex(0)
    half = ArbComplex(1) / 2
    for n in 1:(N - 1)
        nn = ArbComplex(n)
        acc += sqrt(2 * nn + 1) / (nn - half)^2
    end
    a = ArbComplex(N) - half                    # N - 1/2
    tail = hurwitz_zeta(ArbComplex(3) / 2, a)   # ζ(3/2, N-1/2)
    factor = sqrt(2 + 2 / a)
    return acc + factor * tail
end

@doc raw"""
    compute_beta_K(K::Integer; N::Integer = 1000)

An upper bound ``\beta_K \ge \|\Pi_K L (I - \Pi_K)\|_{H^2(D_1)}``, the norm of the block ``B`` of the
one-sided truncation in lem:one-sided-resolvent:

```math
\beta_K = \sum_{n=1}^{N-1} \frac{\sqrt{2n+1}}{n^2}\Bigl(\frac{n+1}{n+2}\Bigr)^{K+1}
         + \sqrt{2 + 1/N}\,\zeta(3/2, N).
```

Proof. ``\|B\| \le \|L(I - \Pi_K)\|``. A function of ``\operatorname{Ran}(I - \Pi_K)`` is
``f = (w-1)^{K+1} g`` with ``\|g\| = \|f\|`` in ``H^2(D_1)`` (a shift of the Taylor coefficients at
``1``), and ``Lf = \sum_n \psi_n\,(\tau_n - 1)^{K+1}\,(g\circ\tau_n)`` with ``\tau_n(w) = 1/(n+w)``,
``\psi_n(w) = (n+w)^{-2}``. On ``D_1``, ``\operatorname{Re} w > 0``, so ``|\psi_n| \le n^{-2}``; and
``u = w + n`` ranges over the disc ``|u - (n+1)| < 1``, which ``u \mapsto 1 - 1/u`` maps onto a disc
symmetric about the real axis with real diameter ``[(n-1)/n, (n+1)/(n+2)]``, so
``\sup_{D_1}|\tau_n - 1| = (n+1)/(n+2)``. Multiplication by a bounded holomorphic function has norm
at most its supremum on ``H^2(D_1)``, and ``\|g\circ\tau_n\|_{H^2(D_1)} \le
\|g\circ\tau_n\|_{H^2(D_{3/2})} \le \sqrt{2n+1}\,\|g\|_{H^2(D_1)}`` (`lem:comp-norm`; the restriction
``H^2(D_{3/2}) \to H^2(D_1)`` has norm at most ``1``). Summing gives the series; for ``n \ge N`` the
factor ``((n+1)/(n+2))^{K+1} \le 1`` is dropped and ``\sqrt{2n+1}/n^2 \le \sqrt{2 + 1/N}\,n^{-3/2}``,
whose sum is ``\sqrt{2 + 1/N}\,\zeta(3/2, N)``. Evaluated in Arb, like [`compute_C2`](@ref).
"""
function compute_beta_K(K::Integer; N::Integer = 1000)
    K >= 0 || throw(ArgumentError("K must be ≥ 0"))
    N >= 1 || throw(ArgumentError("N must be ≥ 1"))
    acc = ArbComplex(0)
    for n in 1:(N - 1)
        nn = ArbComplex(n)
        acc += sqrt(2 * nn + 1) / nn^2 * ((nn + 1) / (nn + 2))^(K + 1)
    end
    NN = ArbComplex(N)
    tail = hurwitz_zeta(ArbComplex(3) / 2, NN)     # ζ(3/2, N)
    return acc + sqrt(2 + 1 / NN) * tail
end

"""
    compute_Δ(K; N=1000)

Compute the truncation error bound Δ for the rank-K Galerkin approximation
of the GKW operator (Corollary 4.1 in reference):

```math
\\|L_1 - (L_1)_K\\|_{H^2(D_1)} \\leq C_2 \\cdot (2/3)^{K+1} =: \\Delta(K)
```
"""
function compute_Δ(K; N = 1000)
    return compute_C2(N) * (ArbComplex(2) / 3)^(K + 1)
end

"""
    is_certified(cert, K; polynomial=nothing)

Check if an eigenvalue certification result satisfies the small-gain condition
``α = \\|resolvent\\| \\cdot Δ(K) < 1`` for the GKW operator.

Returns `(is_certified::Bool, certified_resolvent_bound)`.
"""
function is_certified(cert, K; polynomial = nothing)
    α = abs(cert.resolvent_original * compute_Δ(K))
    return α < 1, cert.resolvent_original / (1 - α)
end

# ============================================================================
# H²(D_r) Whitening Transforms (Section 6-7 in reference)
# ============================================================================

"""
    h2_whiten(A::AbstractMatrix, r::Real)

Apply the H²(D_r) whitening transform to matrix `A`.

The H²(D_r) operator norm is ``\\|M\\|_{(r)} = \\|C_r M C_r^{-1}\\|_2``
where ``C_r = \\text{diag}(r^n)_{n=0}^{N-1}``.

This function returns the whitened matrix ``C_r A C_r^{-1}``, so that
Euclidean norms of the result equal H²(D_r) norms of the original.
"""
function h2_whiten(A::AbstractMatrix, r::Real)
    N = size(A, 1)
    @assert size(A, 2) == N "Matrix must be square"
    T = promote_type(eltype(A), typeof(r))
    pow = [T(r)^k for k in 0:(N - 1)]
    C = Diagonal(pow)
    Cinv = Diagonal(inv.(pow))
    return C * A * Cinv
end

# ============================================================================
# Rigorous Arb → Float64 / BigFloat upper bounds
# ============================================================================

"""
    _arb_to_float64_upper(x)

Convert an ArbReal ball to a rigorous Float64 upper bound.

Returns `midpoint(x) + radius(x) + conversion_error`, converted to Float64
with upward rounding. The conversion error accounts for the precision lost
when truncating the Arb midpoint to Float64.
"""
function _arb_to_float64_upper(x)
    x_real = real(x)
    mid_arb = ArbNumerics.midpoint(x_real)
    rad_arb = ArbNumerics.radius(x_real)

    mid_f64 = Float64(mid_arb)
    rad_f64 = Float64(rad_arb)

    # Conversion error: |mid_arb - mid_f64|
    mid_big = parse(BigFloat, string(mid_arb))
    conv_err = Float64(abs(mid_big - BigFloat(mid_f64)))

    # Rigorous upper bound
    setrounding(Float64, RoundUp) do
        mid_f64 + rad_f64 + conv_err
    end
end

"""
    _arb_to_bigfloat_upper(x)

Convert an ArbReal ball to a rigorous BigFloat upper bound.

Returns `midpoint(x) + radius(x)` converted to BigFloat with upward rounding.
At matching precision (BigFloat ≥ Arb), the midpoint conversion is exact and
no conversion error needs to be tracked.
"""
function _arb_to_bigfloat_upper(x)
    x_real = real(x)
    mid_bf = BigFloat(ArbNumerics.midpoint(x_real))
    rad_bf = BigFloat(ArbNumerics.radius(x_real))
    setrounding(BigFloat, RoundUp) do
        mid_bf + rad_bf
    end
end

end # module
