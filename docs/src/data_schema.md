# Data format (schema `gkw-certified/2`)

This is the format of the certified files in the Dataverse deposit
[doi:10.7910/DVN/HKM3Y2](https://doi.org/10.7910/DVN/HKM3Y2). `GKWExperiments.GKWData` reads it (see [Data](data.md)). Every
column name says which object is bounded, against what, and in which norm.

## Conventions

- **Operator and space.** ``L`` is the GKW transfer operator on ``H^2(D_1)``,
  where ``D_1`` is the disc of radius 1 centred at 1. A function is
  ``f = \sum_k f_k (x-1)^k`` with ``\|f\| = (\sum_k |f_k|^2)^{1/2}``, so the
  norm of a coefficient vector is its ``\ell^2`` norm. ``L_K`` is the Galerkin
  truncation of size ``K+1``. ``P_j`` and ``P_{K,j}`` are the Riesz projectors of
  ``L`` and ``L_K`` for the excluding circle ``\Gamma_j``.
- **Midpoints and radii.** A column ending in `_mid` holds a midpoint written in
  full precision; read at the `precision_bits` of the header, it gives back the
  midpoint exactly. A column ending in `_rad` holds a rigorous upper bound,
  written as the least decimal of seven significant digits that is at least it. The suffix `_L` means the bound is against the
  object of the infinite-dimensional operator ``L``. The suffix `_finite` means
  it is against the object of ``L_K`` only, and is given for diagnostics.
- **Normalisation.** ``\hat v_j`` is a unit coefficient vector, and its sign is
  fixed by ``\hat v_j(1) > 0`` (the coefficient of ``(x-1)^0``). The driver
  certifies ``v_j(1) \neq 0``. ``\hat u_j`` is the dual vector with
  ``\hat u_j(\hat v_j) = 1``. ``\hat\ell_j(\mathbf 1) = \hat u_j((x-1)^0)``. The true
  eigenvector ``v_j`` is normalised by ``\langle v_j, \hat v_j\rangle = 1``.
  With these choices the signs no longer depend on the Schur phase.
- **File layout.** Each file is tab-separated text. It starts with `#` comment
  lines, the first of which is `# schema: gkw-certified/2`. The comment lines
  also give `K`, the precision in bits, the git commit of GKWExperiments.jl and
  the date. The first non-comment line is the header row.

## `gkw_spectral_data.tsv`

One row per eigenvalue ``j = 1, \dots, N``.

| column | meaning |
|---|---|
| `j` | index, by decreasing ``\lvert\lambda_j\rvert`` |
| `lambda_mid`, `lambda_rad` | ``\lvert\lambda_j - \texttt{lambda\_mid}\rvert \le \texttt{lambda\_rad}`` for the eigenvalue ``\lambda_j`` of ``L`` |
| `circle_center`, `circle_radius` | the excluding circle ``\Gamma_j`` |
| `eps_K` | ``\lVert L - L_K\rVert`` bound used |
| `resolvent_sup_LK` | ``\sup_{z\in\Gamma_j}\lVert (z - L_K)^{-1}\rVert`` (upper bound) |
| `alpha` | small-gain factor on ``\Gamma_j``, ``< 1`` |
| `resolvent_sup_L` | ``\sup_{z\in\Gamma_j}\lVert (z - L)^{-1}\rVert`` (``M_{\infty,j}``) |
| `proj_err_L_LK` | ``\lVert P_j - P_{K,j}\rVert`` (``\vartheta_j``) |
| `proj_rad_L` | ``\lVert P_j - \hat v_j \otimes \hat u_j\rVert``, the operator norm of the error of the computed rank-one projector against the true one |
| `ell1_mid` | ``\hat\ell_j(\mathbf 1)`` |
| `ell1_rad_finite` | ``\lvert \ell_{K,j}(\mathbf 1) - \texttt{ell1\_mid}\rvert``, with ``L_K``'s functional paired with ``\hat v_j`` |
| `P1_rad_L` | ``\lVert P_j \mathbf 1 - \texttt{ell1\_mid}\cdot \hat v_j\rVert``. This is the number the expansion of ``L^n\mathbf 1`` uses, and it may be sharper than `proj_rad_L` |
| `v_rad_finite` | ``\lVert v_{K,j} - \hat v_j\rVert`` for the eigenvector of ``L_K`` |
| `v_rad_L` | ``\lVert v_j - \hat v_j\rVert`` for the eigenvector of ``L`` |
| `ell1_sign_certified` | `YES` if ``\lvert\texttt{ell1\_mid}\rvert >`` the radius of ``\ell_j(\mathbf 1)`` |

## `gkw_eigenvectors.tsv` and `gkw_duals.tsv`

These use a long format with columns `j`, `k`, `value`, for ``k = 0, \dots, K``.
`value` is the coefficient of ``(x-1)^k`` in ``\hat v_j`` (eigenvectors), or
``\hat u_j((x-1)^k)`` (duals). The duals are the rows of the computed spectral
projectors, and they give ``\hat\ell_j(f)`` for any initial density ``f``.

## `gkw_tail.tsv`

Key/value rows with header `key`, `value`. They bound the remainder of the
expansion
``L^n f = \sum_{j \le N} \lambda_j^n P_j f + R_N(n) f``, ``Q_N = I - \sum_{j\le N} P_j``,
in one of two ways. Through ``M_{\mathrm{tail}}``,
``\lVert R_N(n) f\rVert \le \rho^{n+1} M_{\mathrm{tail}} \lVert Q_N f\rVert``. Through the
resolvent of the matrix alone, when the file carries `M_A`, `beta_K` and `eps_K`
(prop:tail-one-space of the paper; `GKWData.tail_bound` uses it then):
``\lVert R_N(n) f\rVert \le \frac{\rho^{n+1}}{1-\alpha_\rho}\bigl(M_A\lVert Q_N f\rVert
+ \frac{\beta_K M_A + 1}{\rho}\,\eta_N(f)\bigr)``, with
``\alpha_\rho = \varepsilon_K (M_A^2(1+\beta_K^2/\rho^2) + 1/\rho^2)^{1/2}`` and
``\eta_N(f) \le \min(\sum_j e_j, \varepsilon_K \sum_j \lVert P_j f\rVert/\lvert\lambda_j\rvert)``.

| key | meaning |
|---|---|
| `N` | number of eigenvalues in the expansion |
| `rho` | radius of the separating circle, ``\lvert\lambda_{N+1}\rvert < \rho < \lvert\lambda_N\rvert`` |
| `M_tail` | ``\sup_{\lvert z\rvert=\rho}\lVert (z - L)^{-1}\rVert`` |
| `Q1_norm` | ``\lVert Q_N \mathbf 1\rVert`` |
| `Q_norm` | ``\lVert Q_N\rVert`` (operator norm) |
| `M_A` | ``\sup_{\lvert z\rvert=\rho}\lVert (z - A_K)^{-1}\rVert``, the matrix alone |
| `beta_K` | ``\lVert \Pi_K L (I - \Pi_K)\rVert`` |
| `K`, `precision_bits`, `eps_K` | discretisation, arithmetic and ``\lVert L - \Pi_K L\rVert`` |

## `gkw_Fn_error.tsv` and `gkw_Fn_values.tsv`

Written by `examples/gkw_spectrum.jl` from the files above through `GKWData`, for
``D_n^{(j_0)}(x) = \int_0^x (L^n\mathbf 1 - \sum_{j<j_0}\lambda_j^nP_j\mathbf 1)``
(``j_0 = 1``: ``F_n``; ``j_0 = 2``: ``F_n(x) - \log_2(1+x)``). `gkw_Fn_error` has `n`, `j0`,
`err_tail`, `err_modes`, whose sum bounds the error of the expansion in the supremum norm on
``[0,1]`` before rounding (`GKWData.expansion_error`); `gkw_Fn_values` has `n`, `j0`, `x`,
`value_mid`, `value_rad`, with ``\lvert D_n^{(j_0)}(x) - \texttt{value\_mid}\rvert \le
\texttt{value\_rad}`` (`GKWData.partial_distribution`) at ``x = i/128``.

## `gkw_circle_samples.tsv` and `gkw_circle_arcs.tsv`

The whole cover of every circle certified by `examples/gkw_spectrum.jl` (CertifiedPseudospectra's
`CircleTrace`): `circle` is ``j`` for the isolation circle ``\Gamma_j`` (centre and radius in
`gkw_spectral_data`) and `0` for ``|z| = \rho`` (`gkw_tail`). In `gkw_circle_samples`, one row per
point evaluated, ``z = c + r e^{i\theta}`` computed in the precision of the circle: `sigma11_lo`
and `sigma22_lo` are certified lower bounds of ``\sigma_{\min}(G_{11} - z)`` and of
``1/\lVert(G_{22} - z)^{-1}\rVert``, and `floor_lo` is thm:assembly's lower bound of
``\sigma_{\min}(A_K - z)`` at that point, with the ``\gamma_1``, ``\gamma_2`` of the header (`0` where
the hypothesis fails). In `gkw_circle_arcs`, one row per arc tested: the arc-wise lower bounds
(endpoints minus the Lipschitz margin), the floor from them and whether it passed (`accepted`);
the accepted arcs cover the circle, and the least `floor_lo` among them is the circle's floor.
Every number is a Float64 written in full and read back exactly.

## Other files

- `gkw_resolvent_certification.tsv`: the certification of each ``\Gamma_j``, as
  described in its header.
- `gkw_pseudospectra_regions.tsv` and `gkw_pseudospectra.tsv`: the grids and the
  certified bounds `smin_lo` ≤ ``\sigma_{\min}(z - L_K)`` ≤ `smin_hi`, in the
  same format as the files read by the Explore online page.
- `gkw_matrix_K{K}.tsv.gz`, `gkw_schur_Q_K{K}.tsv.gz`, `gkw_schur_T_K{K}.tsv.gz`,
  `gkw_schur_error_K{K}.tsv`: the Galerkin matrix and its Schur factors.
- `README.md`: this description, together with the certification log.

## The first deposit

The first version of the deposit used another layout, whose error columns
were computed with an earlier form of the resolvent bridge and whose signs of
``\ell_j(\mathbf 1)`` and ``v_j`` followed the phase of the Schur vectors. Its
files are not part of the current version. `GKWData` does not read them.
