# Plot and Figure Instructions for `two_stage_results.tex`

## Eigenfunction plots

- Plot eigenfunctions `v_j(x)` in batches of 10 on a 2x5 grid (10 panels per figure)
- Batches: 1-10, 11-20, 21-30, 31-40, 41-50
- Evaluate on `[0.01, 0.99]` using the shifted monomial basis `{(x-1)^k}`
- Each panel shows eigenvalue `lambda_j` and spectral coefficient `ell_j(1)` in the title
- Use adaptive formatting for titles (fixed-point for large eigenvalues, scientific for small)
- Data source: `eigenvectors_K512_P1024.txt` (K=512, 1024-bit precision)
- Output: `eigenfunctions_1_10.pdf`, ..., `eigenfunctions_41_50.pdf`

## Batch overlay plots (zoomed)

- 10 eigenfunctions per overlay, with batch-specific x-range and Markov partition
- Zooming reveals fine structure on progressively smaller Gauss map cylinders:
  - **v_1–v_10**: x ∈ [0.01, 0.99], Markov partition n = 2..10
  - **v_11–v_20**: x ∈ [0.01, 0.5], Markov partition n = 10..20
  - **v_21–v_30**: x ∈ [0.005, 0.25], Markov partition n = 20..30
  - **v_31–v_40**: x ∈ [0.003, 0.125], Markov partition n = 30..40
  - **v_41–v_50**: x ∈ [0.002, 0.1], Markov partition n = 40..50
- Output: `eigenfunctions_1_10_overlay.pdf`, ..., `eigenfunctions_41_50_overlay.pdf`

## All-50 overlay plot

- All 50 eigenfunctions overlaid on same axes (x ∈ [0.01, 0.99])
- Include Gauss map Markov partition (vertical lines at `x = 1/n`, `n = 2, ..., 10`)
- Output: `eigenfunctions_all_overlay.pdf`

## Spectral approximant

- Plot `S_50(n, x) = sum_{j=1}^{50} lambda_j^n * ell_j(1) * v_j(x)` for n = 0, 1, 2, 5, 10
- Uses all 50 eigenvalues (was 20 previously)
- Output: `spectral_approximant.pdf`

## Convergence plot

- Plot `S_50(n, x) / lambda_1^n` converging to `ell_1(1) * v_1(x)` (dashed black)
- n = 0, 1, 2, 5, 10, 20
- Output: `spectral_convergence.pdf`

## Eigenvector coefficient tables

- Tables for all 50 eigenvectors (j=1 to j=50)
- Show first 50 coefficients `[v_j]_k` (k=0..49) in two-column layout (k=0..24 | k=25..49)
- Data source: `eigenvectors_K512_P1024.txt`
- Error bound `delta_j` in table header comes from Schur orthogonality defect + reconstruction error (NOT from NK radius)
- For K=512 data: radii from `spectral_coefficients_K512_P1024.txt`

## Generating plots

```bash
julia --project --startup-file=no scripts/generate_eigenfunction_plots.jl
```

## Data files used

- `eigenvectors_K512_P1024.txt` — 513 coefficients x 50 eigenvectors (BigFloat)
- `spectral_coefficients_K512_P1024.txt` — eigenvalues, ell_j(1), radii at K=512
- `certified_spectral_data_50.tex` — K=256 certification (35/50 NK-certified)
- `certified_spectral_data_K512.tex` — K=512 certification (50/50 sign-certified)
