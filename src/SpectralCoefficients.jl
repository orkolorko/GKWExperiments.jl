@doc raw"""
    SpectralCoefficients

The spectral coefficients ``\ell_j(\mathbf 1)``, the coefficients of ``P_j\mathbf 1`` and the dual
functionals ``\ell_j(e_k)`` of the leading eigenvalues of the GKW operator, from one Schur pair
``(Q, \tilde T)`` of the truncation ``A_K`` (``\tilde T`` upper triangular, ``Q`` nearly unitary),
without reordering the Schur form.

For the eigenvalue ``\lambda = \tilde T_{pp}`` at position ``p`` of the diagonal, the spectral
projector of ``\tilde T`` is ``P_{\tilde T} = x y^*`` with ``x`` the right eigenvector supported on
``1..p`` and ``y`` the left eigenvector supported on ``p..n``, normalised by ``x_p = y_p = 1``, so
that ``y^*x = 1``; both come from triangular substitutions in ball arithmetic, which enclose the
exact vectors of the point matrix ``\tilde T`` whenever no divisor ``\tilde T_{ii} - \lambda`` contains
``0``. With ``P_c = Q P_{\tilde T} Q^*``, BallArithmetic's `spectral_projector_error_bound`
(proved in its docstring) gives

```math
\|P_{A_K}(\Gamma) - P_c\| \le r\,M_A\bigl(\delta + \varepsilon M_{\tilde T}\sqrt{1+\delta}\bigr),
```

with ``M_A \ge \sup_\Gamma\|(zI - A_K)^{-1}\|``, ``\delta \ge \|Q^*Q - I\|``,
``\varepsilon \ge \|A_K Q - Q\tilde T\|`` over the ball ``A_K``, and ``\Gamma`` a circle of radius ``r``
around ``\lambda`` holding no other eigenvalue. For ``u \in \operatorname{Ran}\Pi_K``,
``P_{L_K}u = P_{A_K}u`` (lem:one-sided-resolvent), and ``\|P_L - P_{L_K}\| \le \vartheta`` by the
resolvent bridge (`projector_approximation_error_rigorous`). Every entry of the vectors below is
therefore enclosed by its ball widened by ``r M_A(\ldots) + \vartheta``.

``P_c e_0 = (Qx)\,\overline{(Qy)_0}`` and ``e_0^* P_c = (Qx)_0\,(Qy)^*``, ``O(n^2)`` operations.
"""
module SpectralCoefficients

using LinearAlgebra
using BallArithmetic

export load_schur_pair, schur_pair_defects, triangular_eigvec_balls, SpectralCoefficient,
    spectral_coefficient, normalized_eigenpair

"""
    load_schur_pair(qfile, tfile, n) -> (Q, T)

The Schur factors written by `scripts/prepare_dataverse_K1024.jl` (gzip TSV, lines `i j re im`,
0-indexed; `T` upper triangle only), parsed at the current BigFloat precision. Nothing about them
is assumed: their defects are measured by [`schur_pair_defects`](@ref).
"""
function load_schur_pair(qfile::AbstractString, tfile::AbstractString, n::Integer)
    function read_gz(file, M)
        open(`gzip -dc $file`) do io
            for line in eachline(io)
                (isempty(line) || startswith(line, '#') || !isdigit(line[1])) && continue
                f = split(line, '\t')
                i, j = parse(Int, f[1]) + 1, parse(Int, f[2]) + 1
                M[i, j] = Complex(parse(BigFloat, f[3]), parse(BigFloat, f[4]))
            end
        end
        return M
    end
    Q = read_gz(qfile, zeros(Complex{BigFloat}, n, n))
    T = read_gz(tfile, zeros(Complex{BigFloat}, n, n))
    return Q, T
end

"""
    schur_pair_defects(A::BallMatrix, Q, T) -> (δ, ε)

`δ ≥ ‖Q*Q − I‖₂` and `ε ≥ ‖AQ − Q triu(T)‖₂` over the ball `A`, by ball products and
`upper_bound_L2_opnorm`. Cost: two products of size `n`.
"""
function schur_pair_defects(A::BallMatrix, Q::AbstractMatrix, T::AbstractMatrix)
    n = size(Q, 1)
    Qb = BallMatrix(Q)
    Tb = BallMatrix(Matrix(UpperTriangular(T)))
    Ab = eltype(mid(A)) <: Complex ? A : BallMatrix(complex.(mid(A)), rad(A))
    δ = upper_bound_L2_opnorm(Qb' * Qb - BallMatrix(Matrix{eltype(Q)}(I, n, n)))
    ε = upper_bound_L2_opnorm(Ab * Qb - Qb * Tb)
    return δ, ε
end

"""
    triangular_eigvec_balls(T, p) -> (x, y)

Ball enclosures of the right and left eigenvectors of the upper triangular point matrix
`triu(T)` at its eigenvalue `λ = T[p, p]`: `x` with `x_p = 1`, `x_i = 0` for `i > p`, and
`y` with `y_p = 1`, `y_i = 0` for `i < p`, by back and forward substitution in ball arithmetic.
Throws if a divisor `T[i, i] − λ` is not certified nonzero (λ not simple).
"""
function triangular_eigvec_balls(T::AbstractMatrix, p::Integer)
    n = size(T, 1)
    λ = T[p, p]
    E = eltype(T)
    R = real(E)
    z = Ball(zero(E), zero(R))
    x = fill(z, n)
    x[p] = Ball(one(E), zero(R))
    for i in (p - 1):-1:1
        s = z
        for k in (i + 1):p
            s += Ball(T[i, k], zero(R)) * x[k]
        end
        d = Ball(T[i, i], zero(R)) - Ball(λ, zero(R))
        abs(mid(d)) > rad(d) || error("T[$i,$i] − λ not certified nonzero")
        x[i] = -s / d
    end
    y = fill(z, n)                     # y holds conj of the left eigenvector entries' conjugates:
    y[p] = Ball(one(E), zero(R))       # we store w_i = conj(y_i), so that w^T (T − λ) = 0
    for i in (p + 1):n
        s = z
        for k in p:(i - 1)
            s += y[k] * Ball(T[k, i], zero(R))
        end
        d = Ball(T[i, i], zero(R)) - Ball(λ, zero(R))
        abs(mid(d)) > rad(d) || error("T[$i,$i] − λ not certified nonzero")
        y[i] = -s / d
    end
    return x, y                        # y here is w = conj(left eigenvector): P_T = x wᵀ
end

@doc raw"""
    SpectralCoefficient

For one eigenvalue: `lambda` the diagonal entry of `T`; `ell1` a ball containing
``e_0^*P_j e_0 = \ell_j(\mathbf 1)\,v_j(1)``, which does not depend on how ``v_j`` is
normalised (``P_j = v_j \otimes \ell_j``); `col` (``P_j e_0``, coefficients ``0..K``) and `row`
(``e_0^*P_j e_k``, ``k = 0..K``) as ball vectors; `err` the widening added to every radius,
`err_schur` + `theta`.
"""
struct SpectralCoefficient
    lambda::Complex{BigFloat}
    ell1::Ball
    col::Vector
    row::Vector
    err_schur::BigFloat
    theta::BigFloat
    err::BigFloat
end

"""
    spectral_coefficient(Q, T, p; δ, ε, M_A, r, theta) -> SpectralCoefficient

The enclosures of the module docstring for the eigenvalue at position `p` of `T`. `M_A` bounds
the resolvent of `A_K` on the circle of radius `r` around `T[p,p]`, `theta` bounds
`‖P_L − P_{L_K}‖` on that circle; `δ`, `ε` from [`schur_pair_defects`](@ref).
"""
function spectral_coefficient(Q::AbstractMatrix, T::AbstractMatrix, p::Integer;
        δ::Real, ε::Real, M_A::Real, r::Real, theta::Real)
    x, w = triangular_eigvec_balls(T, p)          # P_T = x wᵀ
    n = size(Q, 1)
    R = real(eltype(Q))
    Qb = BallMatrix(Q)
    Qx = Qb * BallVector(mid.(x), rad.(x))        # Q x
    # wᵀ Q* = (conj(Q) w)ᵀ conjugated: (wᵀQ*)_k = Σ_i w_i conj(Q_{k,i})
    Qcw = BallMatrix(conj.(Q)) * BallVector(mid.(w), rad.(w))
    eS = spectral_projector_error_bound(; resolvent_bound_A = M_A, contour_radius = r,
        orth_defect = δ, fact_defect = ε)
    err = setrounding(BigFloat, RoundUp) do
        big(eS) + big(theta)
    end
    widen(b) = Ball(mid(b), setrounding(() -> big(rad(b)) + err, BigFloat, RoundUp))
    col = [widen(Qx[i] * Qcw[1]) for i in 1:n]   # P_c e_0 = (Qx) (wᵀQ*)_0
    row = [widen(Qx[1] * Qcw[k]) for k in 1:n]   # e_0^* P_c = (Qx)_0 (wᵀQ*)
    return SpectralCoefficient(T[p, p], col[1], col, row, big(eS), big(theta), err)
end

@doc raw"""
    normalized_eigenpair(sc::SpectralCoefficient) -> (ell1, v, duals)

The convention of the paper: ``v_j`` of unit ``H^2(D_1)`` norm with ``v_j(1) > 0`` (real
eigenvalue, real operator), and ``P_j = v_j \otimes \ell_j``. From ``P_j\mathbf 1 = \ell_j(\mathbf 1)v_j``,

```math
v_j = \frac{P_j\mathbf 1}{s\,\|P_j\mathbf 1\|},\qquad \ell_j(\mathbf 1) = s\,\|P_j\mathbf 1\|,
\qquad s = \operatorname{sign}\bigl((P_j\mathbf 1)(1)\bigr),
```

and from ``e_0^*P_je_k = v_j(1)\,\ell_j(e_k)``, ``\ell_j(e_k) = (e_0^*P_je_k)/v_j(1)``. The norm uses
the coefficients ``0..K`` in `sc.col`; the coefficients of ``P_j\mathbf 1`` beyond ``K`` come only
from ``P_L - P_{L_K}`` (``P_{L_K}\mathbf 1 \in \operatorname{Ran}\Pi_K``), so their norm is at most
`sc.theta`, and ``\|P_j\mathbf 1\|^2`` lies in ``[S, S + \vartheta^2]`` with ``S`` the sum over
``0..K``. Throws unless the sign of ``(P_j\mathbf 1)(1)`` and of the norm are certified. Every
entry is a real ball; the imaginary parts of the complex enclosures are dropped only after
checking that each contains ``0``.
"""
function normalized_eigenpair(sc::SpectralCoefficient)
    toreal(b) = begin
        abs(imag(mid(b))) <= rad(b) || error("an imaginary part is not certified zero")
        Ball(real(mid(b)), rad(b) + abs(imag(mid(b))))
    end
    col = toreal.(sc.col)
    row = toreal.(sc.row)
    c0 = col[1]
    abs(mid(c0)) > rad(c0) || error("the sign of (P_j 1)(1) is not certified")
    s = sign(mid(c0))
    S = sum(b -> b * b, col)                        # ball enclosing Σ_{k≤K} |P_j 1|_k²
    θ = big(sc.theta)
    lo = setrounding(BigFloat, RoundDown) do
        sqrt(max(mid(S) - rad(S), zero(BigFloat)))
    end
    hi = setrounding(BigFloat, RoundUp) do
        sqrt(mid(S) + rad(S) + θ^2)
    end
    lo > 0 || error("the norm of P_j 1 is not certified positive")
    nrm = Ball((lo + hi) / 2, setrounding(BigFloat, RoundUp) do; (hi - lo) / 2 + eps(hi); end)
    ell1 = s * nrm
    v = [b / ell1 for b in col]
    v0 = v[1]
    duals = [b / v0 for b in row]
    return ell1, v, duals
end

end # module
