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

export load_schur_pair, schur_pair_defects, triangular_eigvec_balls, schur_start_frame, SpectralCoefficient,
    spectral_coefficient, normalized_eigenpair, ResidualProjector, residual_projector, tail_projector_one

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

"""
    schur_start_frame(Q, T, m, N; side = :right) -> Matrix{BigFloat}

A starting frame of `m` columns and `N ≥ size(Q, 1)` rows for `refine_frame`, from a Schur pair
`A Q ≈ Q T` of a leading block of the matrix being refined (for instance the pair of `A_1024`
from [`load_schur_pair`](@ref), as a start for `A_2048`), padded with zeros. `side = :right`:
the first `m` Schur vectors, which span the right invariant subspace of `T[1:m, 1:m]`;
`side = :left`: for `p = 1..m` the vector `conj(Q) w_p`, where `wᵀ_p T = T[p,p] wᵀ_p`
(`triangular_eigvec_balls`, midpoints), so that `(conj(Q) w_p)ᵀ A = T[p,p] (conj(Q) w_p)ᵀ` when
`Q` is unitary: a frame for the left eigenvectors of `A`, i.e. the right ones of `Aᵀ`.

Each column is multiplied by the conjugate phase of its entry of largest modulus and its real
part is kept: for a real matrix whose leading eigenvalues are real, as for the GKW operator at
`s = 1`, these spans are real. Nothing about the result is certified or needs to be: it is a
start, and the certificate is formed for the frame `refine_frame` returns.
"""
function schur_start_frame(Q::AbstractMatrix, T::AbstractMatrix, m::Integer, N::Integer;
        side::Symbol = :right)
    n = size(Q, 1)
    (1 <= m <= n && N >= n) || throw(ArgumentError("need 1 ≤ m ≤ $n and N ≥ $n"))
    side in (:right, :left) || throw(ArgumentError("side must be :right or :left"))
    R = real(eltype(Q))
    F = zeros(R, N, m)
    Threads.@threads for p in 1:m
        v = if side === :right
            Q[:, p]
        else
            _, w = triangular_eigvec_balls(T, p)
            conj.(Q) * mid.(w)
        end
        i = argmax(abs.(v))
        F[1:n, p] = real.(v .* (conj(v[i]) / abs(v[i])))
    end
    return F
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

@doc raw"""
    ResidualProjector

What [`residual_projector`](@ref) proves for one simple eigenvalue ``\lambda`` of ``L`` inside a
circle ``\Gamma = \{|z - \hat\lambda| = r\}`` with ``\sup_\Gamma\|(z - L)^{-1}\| \le M``:

- `proj_err` ``\ge \|P - \hat x\hat w^*\|`` (operator norm on ``H^2(D_1)``), ``P = P_L(\Gamma)``;
- `lambda_err` ``\ge |\lambda - \hat\lambda|``;
- `rho_r` ``\ge \|(L - \hat\lambda)\hat x\|``, `rho_l` ``\ge \|\hat w^*(L - \hat\lambda)\|``, `nx`, `nw` the norms;
- `x` ``= \hat x`` (coefficients ``0..K``), `w` the coefficients ``0..K`` of ``\hat w``, scaled so that
  ``\hat w^*\hat x = 1``; ``\hat w`` also has a part ``w_2`` on ``\operatorname{Ran}(I - \Pi_K)``
  (see the lemma), which enters only through `nw`.

**Lemma** (Isaia Nisoli, 2026-12-05). Let ``\Gamma \subset \rho(L)`` hold exactly one eigenvalue of
``L``, simple, ``\hat w^*\hat x = 1``, ``\rho_r = \|(L-\hat\lambda)\hat x\|``,
``\rho_l = \|\hat w^*(L-\hat\lambda)\|``, ``\tau = |\hat w^*(L - \hat\lambda)\hat x|``. If
``q := M\rho_r\|\hat w\| < 1``, then
```math
\|P - \hat x\hat w^*\| \le \frac{M\rho_r\|\hat w\| + M\rho_l\|\hat x\| + M^2\rho_r\rho_l
   + M\rho_r\|\hat x\|\|\hat w\|^2}{1 - q},\qquad
|\lambda - \hat\lambda| \le \frac{\tau + M\rho_r\rho_l}{1 - q}.
```
Proof. ``R(z)\hat x = \hat x/(z-\hat\lambda) + R(z)(L-\hat\lambda)\hat x/(z-\hat\lambda)`` integrated over
``\Gamma`` gives ``P\hat x = \hat x + e_1``, ``\|e_1\| \le M\rho_r``; likewise
``\hat w^*P = \hat w^* + e_2^*``, ``\|e_2\| \le M\rho_l``. As ``P`` has rank one,
``P = (P\hat x)(\hat w^*P)/(\hat w^*P\hat x)`` with ``\hat w^*P\hat x = 1 + \hat w^*e_1``, so
``P - \hat x\hat w^* = (e_1\hat w^* + \hat xe_2^* + e_1e_2^* - (\hat w^*e_1)\hat x\hat w^*)/(1 + \hat w^*e_1)``.
For the eigenvalue, ``LP = \lambda P`` gives
``(\lambda - \hat\lambda)\,\hat w^*P\hat x = \hat w^*(L - \hat\lambda)(\hat x + e_1)``, and
``|\hat w^*(L-\hat\lambda)e_1| \le \rho_l M\rho_r``.

**For the Gauss operator** (``H = H^2(D_1)``, ``V = \operatorname{Ran}\Pi_K``,
``\Pi_K L = \begin{pmatrix}A & B\\ 0 & 0\end{pmatrix}``, ``\|(I-\Pi_K)L\| \le \varepsilon_K``,
``\|B\| \le \beta_K``): ``\hat x \in V`` and ``\rho_r \le \|(A - \hat\lambda)\hat x\| + \varepsilon_K\|\hat x\|``;
``\hat w = (w_1, w_2)`` with ``w_2^* = w_1^*B/\hat\lambda``, so ``\|w_2\| \le \|w_1\|\beta_K/|\hat\lambda|``,
the ``B``-terms of ``\hat w^*(L - \hat\lambda)`` cancel, and
``\rho_l \le \|w_1^*(A - \hat\lambda)\| + \|w_2\|\varepsilon_K``,
``\tau \le |w_1^*(A - \hat\lambda)\hat x| + \|w_2\|\varepsilon_K\|\hat x\|``, ``\hat w^*\hat x = w_1^*\hat x``.
"""
struct ResidualProjector
    lambda::Number
    x::Vector
    w::Vector
    rho_r::BigFloat
    rho_l::BigFloat
    nx::BigFloat
    nw::BigFloat
    tau::BigFloat
    proj_err::BigFloat
    lambda_err::BigFloat
    ok::Bool
end

@doc raw"""
    residual_projector(A::BallMatrix, x, w1, λ; eps_K, beta_K, M) -> ResidualProjector

The bounds of [`ResidualProjector`](@ref) for approximate right and left eigenvectors `x`, `w1`
(coefficients ``0..K``, any precision) of the ball matrix `A` = ``A_K`` at `λ`, with `M ≥ sup_Γ ‖(z − L)⁻¹‖`
on a circle ``Γ = \{|z - \hat\lambda| = r\}`` holding exactly one eigenvalue of ``L`` (both from the
reduction). For a circle ``\{|z - c| = r\}`` with another centre and ``|\hat\lambda - c| < r``, the
proof needs ``\sup_Γ\|(z - L)^{-1}\|\, r/|z - \hat\lambda|``, and `M` must bound that:
``M_Γ\, r/(r - |\hat\lambda - c|)``. `w1` is rescaled so
that ``w_1^*x = 1``, in ball arithmetic. Residuals are formed as ball products (``O(K^2)``).
"""
function residual_projector(A::BallMatrix, x::AbstractVector, w1::AbstractVector, λ::Number;
        eps_K::Real, beta_K::Real, M::Real)
    up(f) = setrounding(f, BigFloat, RoundUp)
    E = complex(BigFloat)
    xb = BallVector(Vector{E}(x))
    Ab = eltype(mid(A)) <: Complex ? A : BallMatrix(complex.(mid(A)), rad(A))
    λb = Ball(E(λ), zero(BigFloat))
    # scale w1 so that w1* x = 1 (ball): w1 ← w1 / conj(w1* x)
    w0 = BallVector(Vector{E}(w1))
    s = sum(conj(w0[i]) * xb[i] for i in eachindex(x))
    abs(mid(s)) > rad(s) || error("w1* x is not certified nonzero")
    wb = BallVector([w0[i] / conj(s) for i in eachindex(x)])
    Wh = BallMatrix(reshape(conj.(mid(wb)), 1, :), reshape(rad(wb), 1, :))   # w1* as a row
    nrm(v) = up(() -> sqrt(sum(abs(mid(b))^2 for b in v) ) + sqrt(sum(rad(b)^2 for b in v)))
    rx = Ab * xb - λb * xb                       # (A − λ) x
    rw = Wh * Ab - λb * Wh                       # w1* (A − λ)
    nx = nrm(xb)
    nw1 = nrm(wb)
    nw2 = up(() -> nw1 * big(beta_K) / abs(E(λ)))   # ‖w₂‖ ≤ ‖w₁‖ β_K / |λ|
    nw = up(() -> sqrt(nw1^2 + nw2^2))
    ε = big(eps_K)
    ρr = up(() -> nrm(rx) + ε * nx)
    ρl = up(() -> nrm(vec(rw)) + nw2 * ε)
    t = sum(rw[1, i] * xb[i] for i in eachindex(x))   # w1*(A − λ)x
    τ = up(() -> abs(mid(t)) + rad(t) + nw2 * ε * nx)
    Mb = big(M)
    q = up(() -> Mb * ρr * nw)
    ok = q < 1
    den = setrounding(() -> 1 - q, BigFloat, RoundDown)
    perr = ok ? up(() -> (Mb * ρr * nw + Mb * ρl * nx + Mb^2 * ρr * ρl + Mb * ρr * nx * nw^2) / den) :
           BigFloat(Inf)
    lerr = ok ? up(() -> (τ + Mb * ρr * ρl) / den) : BigFloat(Inf)
    return ResidualProjector(λ, collect(xb), collect(wb), ρr, ρl, nx, nw, τ, perr, lerr, ok)
end

@doc raw"""
    tail_projector_one(pairs) -> BigFloat

An upper bound on ``\|Q_N\mathbf 1\|``, ``Q_N = I - \sum_{j\le N}P_j``, from the
[`ResidualProjector`](@ref)s `pairs` of the ``N`` eigenvalues: with ``\hat P_j = \hat x_j\hat w_j^*``
and ``\hat w_j^*\mathbf 1 = \overline{\hat w_{j,0}}`` (``\mathbf 1 \in \operatorname{Ran}\Pi_K``),
```math
\|Q_N\mathbf 1\| \le \Bigl\|\mathbf 1 - \sum_j \hat x_j\,\overline{\hat w_{j,0}}\Bigr\|
  + \sum_j \|P_j - \hat P_j\|,
```
the first term in ball arithmetic from the balls `x` and `w`, the second from `proj_err`, with
``\|\mathbf 1\| = 1``.
"""
function tail_projector_one(pairs)
    up(f) = setrounding(f, BigFloat, RoundUp)
    E = complex(BigFloat)
    cb(b) = Ball(E(mid(b)), BigFloat(rad(b)))
    n = length(first(pairs).x)
    r = [Ball(E(k == 1 ? 1 : 0), zero(BigFloat)) for k in 1:n]
    for rp in pairs
        c = conj(cb(rp.w[1]))
        r = [r[k] - cb(rp.x[k]) * c for k in 1:n]
    end
    return up(() -> sqrt(sum(abs(mid(b))^2 for b in r)) + sqrt(sum(rad(b)^2 for b in r)) +
                    sum(rp.proj_err for rp in pairs))
end

end # module
