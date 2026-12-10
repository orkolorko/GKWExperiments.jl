# Explore online

This page lets you compute with the spectral data of the Gauss–Kuzmin–Wirsing
operator directly in the browser. If ``x`` is uniformly distributed in ``[0,1]``
and ``T`` is the Gauss map, the distribution function of ``T^n x`` is

```math
F_n(x) = \int_0^x L^n \mathbf 1
       = \log_2(1+x) + \sum_{j=2}^{100} \lambda_j^n\, \ell_j(\mathbf 1) \int_0^x v_j + R_{100}(n),
```

where ``L`` is the transfer operator, ``v_j`` its eigenfunctions (stored as
coefficients in the basis ``(x-1)^k``) and ``\ell_j`` the dual functionals.
The ``j=1`` term is ``\log_2(1+x)`` in closed form, so the page computes the
deviation ``F_n - \log_2(1+x)`` without cancellation.

!!! warning "Exploratory, not certified"
    Everything on this page is computed in double precision from a rounded copy
    of the certified data (the files in
    [`data/web/`](https://github.com/orkolorko/GKWExperiments.jl/tree/main/data/web)).
    Absolute errors are of order ``10^{-16}``. The certified enclosures, with
    hundreds of digits, are those of the deposit that `load_spectral_data` reads
    (see [Data](data.md)); the header of each file in `data/web/` names the run
    it was rounded from.
    The tail bound shown is the certified bound
    ``\|R_{100}(n)\| \le C\rho^{n+1}`` from the paper.

```@raw html
<div id="gkw-explore">
<p id="gkw-status" class="gkw-note">Loading data…</p>
</div>
```

## Evaluate Fₙ(x)

```@raw html
<div class="gkw-controls">
  <label>n <input id="gkw-calc-n" type="number" min="0" max="1000" value="1"></label>
  <label>x <input id="gkw-calc-x" type="text" value="1/3" size="10"></label>
  <span class="gkw-note">x can be a decimal or a fraction such as 1/3.</span>
</div>
<div id="gkw-calc-out"></div>
```

## Plot Fₙ

The deviation from the Gauss measure decays like ``|\lambda_2|^n \approx 0.3037^n``.
Scaling it by ``\lambda_2^n`` shows it converging to ``\ell_2(\mathbf 1)\int_0^x v_2``.

```@raw html
<div class="gkw-controls">
  <label>n (list) <input id="gkw-fn-ns" type="text" value="0, 1, 2, 3" size="14"></label>
  <label>show <select id="gkw-fn-mode">
    <option value="dev" selected>F_n(x) − log₂(1+x)</option>
    <option value="scaled">(F_n(x) − log₂(1+x)) / λ₂ⁿ</option>
    <option value="F">F_n(x)</option>
    <option value="density">density Lⁿ1(x)</option>
  </select></label>
  <label><input id="gkw-fn-markov" type="checkbox" checked> lines at x = 1/k</label>
</div>
<div id="gkw-fn-plot" class="gkw-plot"></div>
```

## Continued fraction digits

Write ``x = [0; a_1, a_2, \dots]``. Since ``a_{n+1}(x) = k`` exactly when
``T^n x \in (1/(k+1), 1/k]``,

```math
\mathbb P(a_{n+1} = k) = F_n(1/k) - F_n(1/(k+1))
\;\longrightarrow\; \log_2\Bigl(1 + \frac{1}{k(k+2)}\Bigr).
```

```@raw html
<div class="gkw-controls">
  <label>n <input id="gkw-digits-n" type="number" min="0" max="1000" value="1"></label>
  <label>k up to <input id="gkw-digits-kmax" type="number" min="2" max="200" value="12"></label>
  <label><input id="gkw-digits-log" type="checkbox"> log scale</label>
  <label><input id="gkw-digits-rel" type="checkbox"> relative deviation</label>
</div>
<div id="gkw-digits-plot" class="gkw-plot"></div>
<details><summary>Table</summary><div id="gkw-digits-table"></div></details>
```

### Other initial densities

Replace the uniform ``x`` by a random ``x`` with density ``f``. If
``f \in H^2(D_1)``, that is ``f(x) = \sum_k f_k (x-1)^k`` with
``\sum_k |f_k|^2 < \infty`` (``D_1`` is the disc of radius 1 centred at 1), then
``L^n f = \sum_j \lambda_j^n \ell_j(f) v_j + \text{tail}`` with
``\ell_j(f) = \sum_k \ell_j((x-1)^k)\, f_k``.

Of the densities offered, the Gaussian bump (an entire function), the
polynomials ``x^a(1-x)^b`` with integer exponents, and the uniform density are
in ``H^2(D_1)``. Non-integer exponents are not offered, because ``(1-x)^b`` has
a branch point at the centre ``x = 1``. A ``C^\infty`` bump with compact
support, or the indicator of an interval, is not analytic, so it is not in
``H^2(D_1)``. The page can convolve either one with a Gaussian of width
``\sigma``, which gives an entire function. Without the convolution, it shows
only a Monte Carlo estimate: sample ``x \sim f``, apply the Gauss map ``n``
times, count digits. The Monte Carlo estimate is available for every density as
a cross-check.

**Precision.** A thin Gaussian is in ``H^2(D_1)`` but has a huge norm, about
``e^{1/(2\sigma^2)}``. In double precision this costs roughly
``0.22/\sigma^2`` digits: about 5 at ``\sigma = 0.2``, 22 at ``\sigma = 0.1``
and 87 at ``\sigma = 0.05``. So below ``\sigma \approx 0.15`` only Monte Carlo
is meaningful here. The page reports how many digits are lost, checks
``\ell_1(f) = \ell_1(\mathbf 1)\int_0^1 f``, and hides the spectral values when
that check fails. Thinner mollifiers need the functionals ``\ell_j`` in high
precision.

```@raw html
<div class="gkw-controls">
  <label>density <select id="gkw-dens-kind">
    <option value="gauss" selected>Gaussian bump exp(−(x−c)²/2s²)</option>
    <option value="beta">polynomial x^a (1−x)^b, integers a, b</option>
    <option value="compact">C^∞ bump with support [c−s, c+s]</option>
    <option value="indicator">indicator of [c−s, c+s]</option>
    <option value="uniform">uniform</option>
  </select></label>
  <span id="gkw-dens-cs"><label>c <input id="gkw-dens-c" type="number" step="0.05" min="0" max="1" value="0.3"></label>
  <label>s <input id="gkw-dens-s" type="number" step="0.01" min="0.01" value="0.25"></label></span>
  <span id="gkw-dens-mollctl" style="display:none"><label><input id="gkw-dens-moll" type="checkbox" checked> convolve with a Gaussian of width σ =</label>
  <input id="gkw-dens-sigma" type="number" step="0.01" min="0.01" value="0.2"></span>
  <span id="gkw-dens-ab" style="display:none"><label>a <input id="gkw-dens-a" type="number" min="0" max="40" step="1" value="2"></label>
  <label>b <input id="gkw-dens-b" type="number" min="0" max="40" step="1" value="5"></label></span>
</div>
<div class="gkw-controls">
  <label>n <input id="gkw-dens-n" type="number" min="0" max="1000" value="1"></label>
  <label>k up to <input id="gkw-dens-kmax" type="number" min="2" max="60" value="10"></label>
  <label><input id="gkw-dens-log" type="checkbox"> log scale</label>
  <label>samples <input id="gkw-dens-samples" type="number" min="1000" max="5000000" value="200000"></label>
  <button id="gkw-dens-mc" type="button">Run Monte Carlo</button>
</div>
<p id="gkw-dens-info" class="gkw-note"></p>
<div id="gkw-dens-plot" class="gkw-plot"></div>
<div id="gkw-dens-digits" class="gkw-plot"></div>
```

## Fₙ as a power series in (x − 1)

``F_n`` is analytic, and the page writes it as a truncated power series
``F_n(x) \approx \sum_{k=0}^{d} c_k(n)\,(x-1)^k``, with

```math
c_k(n) = a_k + \sum_{j=2}^{100} \lambda_j^n\, \ell_j(\mathbf 1)\, w_{j,k},
\qquad
\log_2(1+x) = \sum_{k \ge 0} a_k (x-1)^k = 1 + \sum_{k\ge1} \frac{(-1)^{k+1}}{k\,2^k \ln 2}\,(x-1)^k ,
```

where ``w_{j,k}`` are the coefficients of ``\int_0^x v_j``, from
``\int_0^x (t-1)^k\,dt = \bigl((x-1)^{k+1} - (-1)^{k+1}\bigr)/(k+1)``.

The number 100 counts eigenmodes, not the degree. Each ``\int_0^x v_j`` is
itself a power series in ``(x-1)``, stored up to ``k = 321``. The coefficients
decay like ``2^{-k}``, because the singularities sit at ``x = -1``. So on
``[0,1]``, where ``|x-1| \le 1``, double precision needs about 50 terms.
The page picks the smallest degree ``d`` for which the dropped terms add up to
at most the chosen tolerance.

```@raw html
<div class="gkw-controls">
  <label>n <input id="gkw-poly-n" type="number" min="0" max="1000" value="1"></label>
  <label>tolerance <select id="gkw-poly-tol">
    <option value="1e-6">1e-6</option><option value="1e-10">1e-10</option><option value="1e-16" selected>1e-16</option>
  </select></label>
  <span class="gkw-note">degree <span id="gkw-poly-deg"></span></span>
  <button id="gkw-poly-copy-julia" type="button">Julia</button>
  <button id="gkw-poly-copy-python" type="button">Python</button>
  <button id="gkw-poly-copy-latex" type="button">LaTeX</button>
</div>
<div id="gkw-poly-tex" class="gkw-tex"></div>
<pre id="gkw-poly-code" class="gkw-code"></pre>
<div id="gkw-poly-plot" class="gkw-plot"></div>
<details><summary>Coefficients</summary><div id="gkw-poly-out"></div></details>
```

## Rate of convergence

```@raw html
<div class="gkw-controls">
  <label>n up to <input id="gkw-conv-nmax" type="number" min="2" max="400" value="40"></label>
</div>
<div id="gkw-conv-plot" class="gkw-plot"></div>
```

The deviation is summed from ``j = 2`` on, so it keeps its relative accuracy
and follows ``|\lambda_2|^n`` far below ``10^{-16}``. The certified tail bound
starts above 1 at ``n = 0``, is below ``10^{-40}`` from ``n = 1`` on, and then
falls by a factor ``\rho \approx 10^{-42}`` per step.

## Eigenvalues

The first 100 eigenvalues alternate in sign. Their ratios approach
``-1/\varphi^2``, with ``\varphi`` the golden ratio. Hover a point to see the
enclosure radius and ``\ell_j(\mathbf 1)``.

```@raw html
<div class="gkw-controls">
  <label><input id="gkw-eig-asym" type="checkbox" checked> compare with φ^(−2(j−1))</label>
</div>
<div id="gkw-eig-plot" class="gkw-plot"></div>
<div id="gkw-ratio-plot" class="gkw-plot"></div>
```

### Pseudospectra

Level sets of ``\sigma_{\min}(zI - L_K)``, computed with certified lower and
upper bounds. Where ``\sigma_{\min}(zI - L_K) > \varepsilon_K = \|L - L_K\|``, the
point ``z`` is in the resolvent set of ``L``. The highlighted contour is
``\sigma_{\min} = \varepsilon_K``, and the circles are the excluding circles ``\Gamma_j``.

```@raw html
<div id="gkw-ps-controls" class="gkw-controls">
  <label>region <select id="gkw-ps-region"></select></label>
  <label><input id="gkw-ps-epsk" type="checkbox" checked> highlight σ_min = ε_K</label>
</div>
<p id="gkw-ps-info" class="gkw-note"></p>
<div id="gkw-ps-plot" class="gkw-plot"></div>
```

## Eigenfunctions

```@raw html
<div class="gkw-controls">
  <label>j (list or range) <input id="gkw-ef-js" type="text" value="1-6" size="12"></label>
  <label><input id="gkw-ef-norm" type="checkbox" checked> normalise to sup = 1</label>
</div>
<div id="gkw-ef-plot" class="gkw-plot"></div>
```

### Removing the leading modes

``F_n^{(j_0)}(x) = \int_0^x \sum_{j \ge j_0} \lambda_j^n \ell_j(\mathbf 1) v_j``.
As modes are removed, the structure at the Markov partition points ``x = 1/k``
becomes visible.

```@raw html
<div class="gkw-controls">
  <label>j₀ = <span id="gkw-rm-j0-val">2</span> <input id="gkw-rm-j0" type="range" min="2" max="100" value="2"></label>
  <label>n (list) <input id="gkw-rm-ns" type="text" value="1, 2, 5" size="10"></label>
  <label><input id="gkw-rm-scale" type="checkbox"> divide by λ<sub>j₀</sub><sup>n</sup></label>
</div>
<div id="gkw-rm-plot" class="gkw-plot"></div>
```

## Data files

The page reads tab-separated files, which you can also download:

```@raw html
<ul>
  <li><a data-gkw-file="eigenvalues.tsv">eigenvalues.tsv</a>: j, λ_j, its enclosure radius, ℓ_j(1), its radius</li>
  <li><a data-gkw-file="eigenfunctions.tsv">eigenfunctions.tsv</a>: coefficients of v_j in the basis (x−1)^k</li>
  <li><a data-gkw-file="tail.tsv">tail.tsv</a>: constants of the tail bound</li>
</ul>
```

Lines starting with `#` give their source. They are written by
`scripts/export_web_data.jl`; optional files (`duals.tsv`,
`pseudospectra_regions.tsv`, `pseudospectra.tsv`) switch on the corresponding
panels when present.
