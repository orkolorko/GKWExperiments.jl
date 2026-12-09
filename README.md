# GKWExperiments

> **2026-08-30 — no numerical method changed, and the results were re-verified
> against the published dataset.**
>
> The changes are to the *environment* and to housekeeping, not to the
> mathematics:
>
> - `Manifest.toml` / `Project.toml`: `BallArithmetic` was pinned through a dev
>   path (`../BallArithmetic.jl`), so the environment behind
>   [`doi:10.7910/DVN/HKM3Y2`](https://doi.org/10.7910/DVN/HKM3Y2) could not be
>   rebuilt from this repository — and that path no longer held the version it
>   claimed. It is now BallArithmetic 0.3.0 from the registry, by tree hash.
> - `scripts/full_certification_50eigs.jl`: the K=256 matrix is now rebuilt when
>   absent instead of being read from a cache that no clone has. Same numbers —
>   `M_inf` agrees to every printed digit either way.
> - `.github/workflows/CI.yml`: dropped a `git clone` of BallArithmetic that was
>   only needed while it was unregistered.
> - `data/tail_bound_N50.txt` and the matching figure: the K=1024 versions,
>   regenerated in February and left uncommitted, replacing weaker K=512 ones.
> - `.paper`: metadata for tooling.
>
> **Verification.** The full pipeline was rerun from scratch under the new
> environment and compared against all 11 files of the published dataset. Of the
> nine regenerated K=1024 files, seven are byte-identical, including
> `gkw_matrix_K1024.tsv.gz`, `gkw_schur_Q/T_K1024.tsv.gz` and
> `gkw_eigenvectors_K1024.tsv`; each reference copy was checksum-verified against
> the Dataverse record before comparison. All 50 eigenvalues, all 50
> `ell_j(1)` coefficients and the 2048-bit Schur factors are bit-identical, and
> `|ell_j(1)| > ell_radius` holds for all 50 in both runs. At K=512 the values
> agree to ~295 significant digits. The only differences are Float64 auxiliary
> bounds (~1e-5 relative) and rigorous radii (~1e-144 to 1e-300), both from
> `BallMatrix` returning BigFloat balls under 0.3.0 where 0.1.1 returned Float64.
>
> A clean clone with no data files was also run end to end, to confirm a reader
> can reproduce this from the repository alone.

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://orkolorko.github.io/GKWExperiments.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://orkolorko.github.io/GKWExperiments.jl/dev/)
[![Build Status](https://github.com/orkolorko/GKWExperiments.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/orkolorko/GKWExperiments.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/orkolorko/GKWExperiments.jl/graph/badge.svg?token=wZBJIXHZH1)](https://codecov.io/gh/orkolorko/GKWExperiments.jl)

`GKWExperiments.jl` collects numerical helpers for studying the Gauss–Kuzmin–
Wirsing (GKW) transfer operator using [ArbNumerics.jl](https://github.com/JeffreySarnoff/ArbNumerics.jl)
and [BallArithmetic.jl](https://github.com/JuliaBallArithmetic/BallArithmetic.jl).
It provides:

- Routines for evaluating Hurwitz and Dirichlet zeta functions
- Galerkin discretisations of the transfer operator
- **Rigorous eigenvalue certification** via resolvent bounds and spectral projectors
- **Spectral expansion** of L^n · 1 with the Gauss problem (convergence to invariant measure)

## Installing

```julia
import Pkg
Pkg.activate(".")
Pkg.instantiate()
```

That is the whole of it. `Manifest.toml` pins every dependency, including
[BallArithmetic.jl](https://github.com/JuliaBallArithmetic/BallArithmetic.jl)
0.3.0, by registry version and tree hash.

> **Do not `Pkg.develop` BallArithmetic.** Earlier versions of this README asked
> you to, because it was not yet registered. It is now, and developing it
> replaces the pinned version with whatever happens to be checked out — which is
> precisely how the environment behind the published dataset became impossible
> to reconstruct. If you want to work on BallArithmetic itself, do it in a
> separate environment.

## Certification Scripts

The `scripts/` directory contains ready-to-run certification examples:

### Basic Certification (`scripts/certify_eigenvalues.jl`)

Certifies eigenvalues and plots L^k · 1 iterates:

```bash
julia --project scripts/certify_eigenvalues.jl
```

Generates `scripts/Lk_iterates.png` showing convergence to the invariant density.

### High-Precision Spectral Expansion (`scripts/high_precision_spectral.jl`)

Computes rigorous spectral expansion L^n · 1 = Σᵢ λᵢⁿ Πᵢ(1) with:
- Certified eigenvalues (λ₁ ≈ 1, λ₂ ≈ -0.3037, ...)
- Spectral projectors for non-normal operators
- Tail error bounds by compactness
- The Gauss problem: ∫₀ˣ Lⁿ·1 dt → log₂(1+x)

```bash
# Serial mode
julia --project scripts/high_precision_spectral.jl

# Distributed mode (4 workers)
julia -p 4 --project scripts/high_precision_spectral.jl
```

The distributed mode uses BallArithmetic's `DistributedExt` extension for parallel
resolvent certification.

## Documentation

The [online documentation](https://orkolorko.github.io/GKWExperiments.jl/dev/)
includes:

- **[Discretization](https://orkolorko.github.io/GKWExperiments.jl/dev/discretization/)**:
  how $A_K$ is assembled and how $\varepsilon_K$ is bounded.
- **[Certification Pipeline](https://orkolorko.github.io/GKWExperiments.jl/dev/certification_pipeline/)**:
  detailed description of the two-script pipeline (resolvent certification,
  Schur-direct block method, transfer bridge, NK refinement, $\ell_j(1)$,
  tail bound, and the K = 1024 variant).

To build the docs locally:

```julia
import Pkg
Pkg.activate("docs")
Pkg.instantiate()
include("docs/make.jl")
```

Documenter writes the generated HTML to `docs/build`.

## How to cite

If you use these computations or their results, please cite the paper (`CITATION.cff` has the same information); the data are on Harvard Dataverse, [doi:10.7910/DVN/HKM3Y2](https://doi.org/10.7910/DVN/HKM3Y2):

```bibtex
@misc{Nisoli2026,
  author        = {Nisoli, Isaia},
  title         = {{Certified spectral approximation of transfer operators and the Gauss map}},
  year          = {2026},
  eprint        = {2602.19435},
  archivePrefix = {arXiv}
}
```
