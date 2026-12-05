```@meta
CurrentModule = GKWExperiments
```

# GKWExperiments.jl

This package contains the computer-assisted part of

> I. Nisoli, *Certified spectral approximation of transfer operators and the
> Gauss map*, [arXiv:2602.19435](https://arxiv.org/abs/2602.19435).

It certifies the leading part of the spectrum of the Gauss–Kuzmin–Wirsing
(GKW) transfer operator

```math
(Lf)(x) = \sum_{n \ge 1} \frac{1}{(x+n)^2}\, f\Bigl(\frac{1}{x+n}\Bigr)
```

acting on the Hardy space ``H^2(D_1)``, and uses it to solve the Gauss–Kuzmin
problem: how fast the distribution of ``T^n x``, for ``T`` the Gauss map and
``x`` uniform, converges to the Gauss measure.

## What is certified

- The first **50 eigenvalues** of ``L`` are simple. Each is enclosed in a ball
  of radius between ``10^{-176}`` (leading ones) and ``10^{-119}`` (``j = 50``).
- In particular the **Wirsing constant** ``\lambda_2`` is known to more than
  175 digits:
  ``\lambda_2 = -0.30366300289873265859744812190155623311087735225365789518824548146722\ldots``
- The spectral coefficients ``\ell_j(\mathbf 1)`` are certified, with their
  signs, for all 50 eigenvalues.
- The **spectral expansion** ``L^n \mathbf 1 = \sum_{j \le 50} \lambda_j^n \ell_j(\mathbf 1) v_j + R_{50}(n)``
  holds with ``\|R_{50}(n)\| \le 3.72 \cdot 10^{21} \cdot (1.01 \cdot 10^{-21})^{n+1}``,
  so the distribution function ``F_n(x) = \int_0^x L^n \mathbf 1`` is known to
  better than ``10^{-20}`` already for ``n = 1``.

## Where to go next

- **[Explore online](explore.md).** Compute ``F_n(x)``, continued fraction
  digit probabilities and more in the browser, from a low-precision copy of the data.
- **[Data](data.md).** The certified data, with hundreds of digits, are
  deposited on Harvard Dataverse:
  [doi:10.7910/DVN/HKM3Y2](https://doi.org/10.7910/DVN/HKM3Y2).
  This page describes the files and how to read them.
- **[Discretization](discretization.md).** How the Galerkin matrix ``A_K`` is
  assembled and how the truncation error ``\varepsilon_K = \|L - L_K\|`` is bounded.
- **[Certification pipeline](certification_pipeline.md).** How the matrix
  computations are lifted to rigorous statements about ``L``.
- **[How to cite](citing.md).** The paper, the code and the data.

## Installing

The package is not registered. Clone the repository and instantiate its
environment; the `Manifest.toml` pins the exact versions used for the paper.

```julia
import Pkg
Pkg.activate(".")
Pkg.instantiate()
```

## A first computation

```julia
julia> using GKWExperiments, ArbNumerics

julia> ArbNumerics.setprecision(128)
128

julia> s = ArbComplex(1//2);

julia> Z, ws = zeta_shift_table_on_circle(s; K=4, N=64);

julia> size(Z), length(ws)
((5, 64), 64)
```

All exported functions are documented in the [API reference](api.md).
