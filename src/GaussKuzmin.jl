@doc raw"""
    GaussKuzmin

The distribution functions of the Gauss problem, ``G_n(x) = \int_0^x (L^n\mathbf 1)(t)\,dt``, and
their spectral expansion, with a certified bound on the error in the supremum norm on ``[0,1]``.

For ``j_0 \ge 1`` let
```math
D_n^{(j_0)}(x) := \int_0^x \Bigl(L^n\mathbf 1 - \sum_{j<j_0}\lambda_j^n P_j\mathbf 1\Bigr)(t)\,dt ,
```
so that ``D_n^{(1)} = G_n`` and, since ``\lambda_1 = 1`` and ``P_1\mathbf 1`` is the invariant
density ``1/(\ln 2\,(1+x))``, ``D_n^{(2)}(x) = G_n(x) - \log_2(1+x)``. The computed approximation is
```math
\widehat F_n^{(j_0)}(x) := \sum_{j=j_0}^{N}\hat\lambda_j^n\int_0^x \hat P_j\mathbf 1,
\qquad \hat P_j\mathbf 1 = \hat x_j\,\overline{\hat w_{j,0}},
```
with ``\hat x_j``, ``\hat w_j`` the vectors of [`residual_projector`](@ref) (``\hat P_j = \hat x_j\hat w_j^*``,
and ``\hat w_j^*\mathbf 1 = \overline{\hat w_{j,0}}`` because ``\mathbf 1 \in V``), evaluated in ball
arithmetic with ``\int_0^x (t-1)^k\,dt = ((x-1)^{k+1} - (-1)^{k+1})/(k+1)``.

**Error.** ``D_n^{(j_0)} - \widehat F_n^{(j_0)} = \int_0^x g`` with
``g = \sum_{j=j_0}^N (\lambda_j^nP_j\mathbf 1 - \hat\lambda_j^n\hat P_j\mathbf 1) + L^nQ_N\mathbf 1``.
For ``g = \sum_k c_k (t-1)^k \in H^2(D_1)``, ``\|g\| = \|c\|_{\ell^2}``,
```math
\sup_{x\in[0,1]}\Bigl|\int_0^x g\Bigr| \le \int_0^1|g| \le \|g\|_{L^2(0,1)}
= \Bigl(\sum_{j,k}\frac{c_j\bar c_k}{j+k+1}\Bigr)^{1/2} \le \sqrt\pi\,\|g\|,
```
the last step by Hilbert's inequality, ``\|(1/(j+k+1))_{j,k\ge0}\|_{\ell^2\to\ell^2} \le \pi``. Each mode
contributes, with ``r_j \ge |\lambda_j - \hat\lambda_j|`` and ``e_j \ge \|P_j - \hat P_j\|``,
```math
\|\lambda_j^nP_j\mathbf 1 - \hat\lambda_j^n\hat P_j\mathbf 1\|
\le \bigl((|\hat\lambda_j| + r_j)^n - |\hat\lambda_j|^n\bigr)\|P_j\mathbf 1\| + |\hat\lambda_j|^n e_j,
\qquad \|P_j\mathbf 1\| \le \|\hat x_j\|\,|\hat w_{j,0}| + e_j ,
```
(``|a^n - b^n| \le (|b| + |a-b|)^n - |b|^n``, ``\|\mathbf 1\| = 1``), and the tail is bounded by
prop:tail-one-space (draft, `GKW1/sections/resolvent-bounds.tex` on the branch
`claude/project-thread-e4djgu` of the paper repository): with ``M_A \ge \sup_{|z|=\rho}\|(z-A_K)^{-1}\|``
and ``\alpha_\rho = \varepsilon_K\sup_{|z|=\rho}\mathcal N(z) < 1`` ([`one_sided_resolvent_bound`](@ref)),
```math
\|L^nQ_N\mathbf 1\| \le \frac{\rho^{n+1}}{1-\alpha_\rho}
\Bigl(M_A\|Q_N\mathbf 1\| + \frac{\beta_K M_A + 1}{\rho}\,\eta_N\Bigr),
```
``\eta_N \le \min\bigl(\sum_j e_j,\ \varepsilon_K\sum_j\|P_j\mathbf 1\|/|\lambda_j|\bigr)`` (its items 1 and
2), and ``\|Q_N\mathbf 1\| \le \|\mathbf 1 - \sum_j\hat P_j\mathbf 1\| + \sum_j e_j``. The hypotheses of
the proposition (exactly ``N`` eigenvalues of ``L`` outside ``|z| = \rho``, all simple, and
``|z| = \rho`` in the resolvent set of ``A_K``) are those certified by the reduction of
`examples/gkw_spectrum.jl` (the exterior count and the isolating discs).
"""
module GaussKuzmin

using BallArithmetic
using ..InfiniteDimensionalLift: one_sided_resolvent_bound, resolvent_bridge_condition

export GaussKuzminExpansion, gauss_kuzmin_expansion, tail_bound, mode_error, fn_sup_error,
    fn_values

const _E = Complex{BigFloat}

# checked: InfiniteDimensionalLift._up / _down -- they return Float64 rounded outward; the bounds
# here stay in BigFloat at the working precision (they reach 1e-300 and below).
# RigorousUlam2D's _up(a::Float64, b::Float64) is an unrelated two-argument routine.
_ru(f) = setrounding(f, BigFloat, RoundUp)
_rd(f) = setrounding(f, BigFloat, RoundDown)
_absup(b) = _ru(() -> abs(BallArithmetic.mid(b)) + BallArithmetic.rad(b))
_cb(b) = Ball(_E(BallArithmetic.mid(b)), BigFloat(BallArithmetic.rad(b)))
_l2up(v) = _ru(() -> sqrt(sum(abs(BallArithmetic.mid(b))^2 for b in v)) +
                     sqrt(sum(BallArithmetic.rad(b)^2 for b in v)))

"""
    GaussKuzminExpansion

What [`gauss_kuzmin_expansion`](@ref) certifies, every bound rounded up: `lambda` (the
``\\hat\\lambda_j``, exact), `lambda_err` ``\\ge |\\lambda_j - \\hat\\lambda_j|``, `proj_err`
``\\ge \\|P_j - \\hat P_j\\|``, `P1` the coefficients of ``\\hat P_j\\mathbf 1`` (balls), `P1_norm`
``\\ge \\|P_j\\mathbf 1\\|``, `Q1` ``\\ge \\|Q_N\\mathbf 1\\|``, `eta1` and `eta2` the bounds of items 1
and 2 on ``\\eta_N``, `alpha` ``\\ge \\alpha_\\rho``, and the inputs `rho`, `M_A`, `beta_K`, `eps_K`;
`sqrtpi` ``\\ge \\sqrt\\pi``.
"""
struct GaussKuzminExpansion
    lambda::Vector{_E}
    lambda_err::Vector{BigFloat}
    proj_err::Vector{BigFloat}
    P1::Vector{Vector{Ball{BigFloat,_E}}}
    P1_norm::Vector{BigFloat}
    Q1::BigFloat
    eta1::BigFloat
    eta2::BigFloat
    alpha::BigFloat
    rho::BigFloat
    M_A::BigFloat
    beta_K::BigFloat
    eps_K::BigFloat
    sqrtpi::BigFloat
end

"""
    gauss_kuzmin_expansion(pairs; rho, M_A, beta_K, eps_K) -> GaussKuzminExpansion

The data of the expansion of ``L^n\\mathbf 1`` from the `ResidualProjector`s `pairs` of the ``N``
eigenvalues of ``L`` outside ``|z| = \\rho``, with `M_A` ``\\ge \\sup_{|z|=\\rho}\\|(z - A_K)^{-1}\\|``,
`beta_K` ``\\ge \\|\\Pi_KL(I-\\Pi_K)\\|`` and `eps_K` ``\\ge \\|L - \\Pi_KL\\|``. Errors if
``\\alpha_\\rho \\ge 1`` or if some ``|\\lambda_j|`` is not certified positive. The statements used
are in the docstring of the module `GaussKuzmin`.
"""
function gauss_kuzmin_expansion(pairs; rho::Real, M_A::Real, beta_K::Real, eps_K::Real)
    N = length(pairs)
    lam = [_E(rp.lambda) for rp in pairs]
    lerr = [BigFloat(rp.lambda_err) for rp in pairs]
    perr = [BigFloat(rp.proj_err) for rp in pairs]
    # P̂_j 1 = x̂_j conj(ŵ_{j,0}), in balls
    P1 = [[_cb(xi) * conj(_cb(rp.w[1])) for xi in rp.x] for rp in pairs]
    P1n = [_ru(() -> _l2up(_cb.(rp.x)) * _absup(rp.w[1]) + perr[j]) for (j, rp) in enumerate(pairs)]
    # ‖Q_N 1‖ <= ‖1 − Σ P̂_j 1‖ + Σ e_j
    r1 = [Ball(_E(k == 1 ? 1 : 0), zero(BigFloat)) for k in eachindex(first(P1))]
    for v in P1
        r1 = r1 .- v
    end
    eta1 = _ru(() -> sum(perr))
    Q1 = _ru(() -> _l2up(r1) + eta1)
    lamlo = [_rd(() -> abs(lam[j]) - lerr[j]) for j in 1:N]
    all(>(0), lamlo) || error("an eigenvalue is not certified nonzero")
    eta2 = _ru(() -> BigFloat(eps_K) * sum(P1n[j] / lamlo[j] for j in 1:N))
    ok, α = resolvent_bridge_condition(one_sided_resolvent_bound(M_A, beta_K, rho), eps_K)
    ok || error("alpha_rho >= 1")
    sqrtpi = _ru(() -> sqrt(BigFloat(π, RoundUp)))
    return GaussKuzminExpansion(lam, lerr, perr, P1, P1n, Q1, eta1, eta2, BigFloat(α),
        BigFloat(rho), BigFloat(M_A), BigFloat(beta_K), BigFloat(eps_K), sqrtpi)
end

"""
    tail_bound(G::GaussKuzminExpansion, n) -> BigFloat

An upper bound on ``\\|L^nQ_N\\mathbf 1\\|``: prop:tail-one-space with
``\\eta_N \\le \\min(`eta1`, `eta2`)``.
"""
function tail_bound(G::GaussKuzminExpansion, n::Integer)
    den = _rd(() -> 1 - G.alpha)
    η = min(G.eta1, G.eta2)
    return _ru(() -> G.rho^(n + 1) / den * (G.M_A * G.Q1 + (G.beta_K * G.M_A + 1) / G.rho * η))
end

"""
    mode_error(G::GaussKuzminExpansion, j, n) -> BigFloat

An upper bound on ``\\|\\lambda_j^nP_j\\mathbf 1 - \\hat\\lambda_j^n\\hat P_j\\mathbf 1\\|``:
``((|\\hat\\lambda_j| + r_j)^n - |\\hat\\lambda_j|^n)\\|P_j\\mathbf 1\\| + |\\hat\\lambda_j|^n e_j``.
"""
function mode_error(G::GaussKuzminExpansion, j::Integer, n::Integer)
    aup = _ru(() -> abs(G.lambda[j]))
    adn = _rd(() -> abs(G.lambda[j]))
    return _ru(() -> ((aup + G.lambda_err[j])^n - _rd(() -> adn^n)) * G.P1_norm[j] +
                     aup^n * G.proj_err[j])
end

"""
    fn_sup_error(G::GaussKuzminExpansion, n, j0) -> (total, tail, modes)

Upper bounds on ``\\sup_{x\\in[0,1]}|D_n^{(j_0)}(x) - \\widehat F_n^{(j_0)}(x)|``: `tail`
``= \\sqrt\\pi`` [`tail_bound`](@ref), `modes` ``= \\sqrt\\pi\\sum_{j_0\\le j\\le N}`` [`mode_error`](@ref),
and `total` their sum.
"""
function fn_sup_error(G::GaussKuzminExpansion, n::Integer, j0::Integer)
    t = _ru(() -> G.sqrtpi * tail_bound(G, n))
    m = _ru(() -> G.sqrtpi * sum((mode_error(G, j, n) for j in j0:length(G.lambda));
        init = zero(BigFloat)))
    return _ru(() -> t + m), t, m
end

# ∫_0^x of the function with coefficients c (in (t − 1)^k), in balls: Q(x − 1) − Q(−1), with
# Q(w) = Σ_k c_k w^{k+1}/(k+1) by Horner
function _integral(c, x::BigFloat)
    d = [c[k] / Ball(_E(k), zero(BigFloat)) for k in eachindex(c)]
    function Q(w)
        wb = Ball(_E(w), zero(BigFloat))
        acc = d[end]
        for k in length(d)-1:-1:1
            acc = d[k] + wb * acc
        end
        return wb * acc
    end
    return Q(x - 1) - Q(BigFloat(-1))
end

"""
    fn_values(G::GaussKuzminExpansion, ns, j0s, xs) -> Dict{Tuple{Int,Int},Vector{Ball}}

Balls enclosing ``\\widehat F_n^{(j_0)}(x)`` at every `x` of `xs` (numbers in ``[0,1]`` exactly
representable at the working precision, so that ``x - 1`` is exact), for each `n` in `ns` and `j0`
in `j0s`, keyed by `(n, j0)`. Widened by `first(fn_sup_error(G, n, j0))` the ball encloses
``D_n^{(j_0)}(x)``, which is real, so the real part of its centre with the same radius does too.
"""
function fn_values(G::GaussKuzminExpansion, ns, j0s, xs)
    N = length(G.lambda)
    xb = BigFloat.(xs)
    all(i -> xb[i] == xs[i] && 0 <= xb[i] <= 1, eachindex(xs)) ||
        error("x must be exact in BigFloat and in [0, 1]")
    I = Vector{Vector{Ball{BigFloat,_E}}}(undef, N)
    Threads.@threads for j in 1:N
        I[j] = [_integral(G.P1[j], x) for x in xb]
    end
    one_b = Ball(_E(1), zero(BigFloat))
    out = Dict{Tuple{Int,Int},Vector{Ball{BigFloat,_E}}}()
    for n in ns
        lp = map(1:N) do j
            p = one_b
            for _ in 1:n
                p = p * Ball(G.lambda[j], zero(BigFloat))
            end
            p
        end
        for j0 in j0s
            out[(n, j0)] = [sum((lp[j] * I[j][i] for j in j0:N);
                init = Ball(_E(0), zero(BigFloat))) for i in eachindex(xb)]
        end
    end
    return out
end

end # module
