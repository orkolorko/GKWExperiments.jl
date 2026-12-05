# Data

## The certified data on Harvard Dataverse

The certified spectral data behind the paper are deposited at

> I. Nisoli, *Eigenvalue, eigenvectors, projection coefficients and data for the GKW map*,
> Harvard Dataverse, [doi:10.7910/DVN/HKM3Y2](https://doi.org/10.7910/DVN/HKM3Y2).

The files come from the certification run at ``K = 1024`` (Galerkin matrix
of size ``1025``) in 2048-bit arithmetic, and follow the
[`gkw-certified/2` schema](data_schema.md), which says exactly what each
radius bounds:

| File | Contents |
|------|----------|
| `gkw_spectral_data.tsv` | For ``j = 1,\dots,50``: ``\lambda_j``, the excluding circles and resolvent bounds, projector errors, ``\ell_j(\mathbf 1)``, eigenvector errors |
| `gkw_eigenvectors.tsv` | Coefficients of ``\hat v_j`` in the basis ``(x-1)^k`` |
| `gkw_duals.tsv` | The dual vectors ``\hat u_j((x-1)^k)``, for other initial densities |
| `gkw_tail.tsv` | The constants of the bound on the remainder ``R_{50}(n)`` |
| `gkw_resolvent_certification.tsv` | Certification of each excluding circle ``\Gamma_j`` |
| `gkw_pseudospectra_regions.tsv`, `gkw_pseudospectra.tsv` | Certified bounds on ``\sigma_{\min}(z - L_K)`` on grids |
| `gkw_matrix_K1024.tsv.gz`, `gkw_schur_Q_K1024.tsv.gz`, `gkw_schur_T_K1024.tsv.gz`, `gkw_schur_error_K1024.tsv` | The Galerkin matrix, its Schur factors and their error bounds |
| `README.md` | Description of every column, and the certification log |

The dataset page has the authoritative list and the checksums. The first
version of the deposit used another layout, which is no longer supported.

### Reading the files

All files are tab-separated text; lines starting with `#` are comments that
describe the columns. BigFloat values are written in full, so parse them with
`parse(BigFloat, …)` after setting the precision:

```julia
setprecision(BigFloat, 2048)
rows = [split(l, '\t') for l in eachline("gkw_spectral_data.tsv")
        if !startswith(l, '#') && !isempty(l)]
header, rows = rows[1], rows[2:end]
col(name) = findfirst(==(name), header)
λ = [parse(BigFloat, r[col("lambda_mid")]) for r in rows]
ℓ = [parse(BigFloat, r[col("ell1_mid")]) for r in rows]
```

The compressed matrices can be streamed with CodecZlib:

```julia
using CodecZlib
open(GzipDecompressorStream, "gkw_matrix_K1024.tsv.gz") do io
    for line in eachline(io)
        startswith(line, '#') && continue
        i, j, re, im = split(line, '\t')
        # …
    end
end
```

In Python, `pandas.read_csv(path, sep="\t", comment="#", dtype=str)` keeps the
full-precision strings, which `mpmath.mpf` can parse.

## Working with the data in Julia

The package can download the deposit and run the computations of the
[Explore online](explore.md) page in BigFloat arithmetic:

```julia
using GKWExperiments

dir = download_certified_data()          # into ~/.gkw-data, skips files already there
d = load_spectral_data(dir)              # 2048-bit, K = 1024
is_certified_data(d)                     # true for the gkw-certified/2 files
# d = load_spectral_data(:repo)          # offline, from data/ in this repository

distribution_function(d, 1, 1//3)        # F_1(1/3), as mid ± rad
tail_bound(d, 1)                         # bound on the truncation error, < 1e-20
digit_probability(d, 1, 1)               # P(a_2 = 1)
gauss_kuzmin(1)                          # its limit, log2(4/3)
ps = power_series(d, 1; tol = big(10)^-50) # F_1 in powers of (x - 1):
                                         # ps.coefficients, ps.truncation
eigenfunction(d, 2, 0.5)                 # v_2(1/2)
partial_distribution(d, 5, 0.3, 6)       # F_5^(6)(0.3), first five modes removed
```

`download_certified_data(; all = true)` also fetches the Galerkin matrix and
the Schur factors (several hundred MB). `scripts/explore_local.jl` reproduces
the plots of the Explore page.

Each function returns an `Enclosure`, printed as `mid ± rad`. The radius is
rigorous for the deposit, whose files follow the
[`gkw-certified/2` schema](data_schema.md). The radius accounts for the
enclosures of ``\lambda_j``, the errors of the computed spectral projectors
against those of ``L``, the remainder ``R_{50}(n)`` and the rounding errors of
the BigFloat evaluation. The docstring of `deviation` gives the error budget.
With the dual vectors, `distribution_function`, `digit_probability` and
`deviation` also accept `density = f`, the coefficients of an initial density
in ``(x-1)^k``.

The files in `data/` are **not certified**: their error columns come from an
earlier form of the resolvent bridge. `load_spectral_data(:repo)` reads them for
their midpoints only, and reports every radius as `NaN`.

## Files in this repository

The `data/` folder holds the same results in the form the paper's tables are
generated from, together with the LaTeX tables and figures that the paper
includes (`numerical_results_subsections.tex`, `supplementary_material.tex`
and the PDF figures).

`data/web/` holds a **low-precision copy** (Float64) used by the
[Explore online](explore.md) page:

| File | Columns |
|------|---------|
| `eigenvalues.tsv` | `j`, `lambda`, `lambda_radius`, `ell1`, `ell1_radius` |
| `eigenfunctions.tsv` | `k`, `v_1` … `v_50`: coefficients of ``v_j`` in ``(x-1)^k``, ``k \le 255`` |
| `tail.tsv` | `key`, `value`: the constants of the tail bound |

These are written by `scripts/export_web_data.jl`. They are rounded to double
precision and are **not** certified; use the Dataverse files for anything
rigorous.
