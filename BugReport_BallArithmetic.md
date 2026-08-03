# BallArithmetic.jl Bug/Performance Report (Unified)

Collected issues from GKWExperiments.jl development. Filed Feb 2026.

---

## 1. `forward_substitution` fix: correctness verified, performance issue for large matrices

### Summary

The `forward_substitution`-based fix for `_sylvester_triangular_direct_ball` resolves the
`∥S_A∥_∞ must be < 1` crash (see history below). `compute_spectral_coefficient` now produces
correct results for 513×513 BigFloat matrices at 1024-bit precision, verified against an
independent direct triangular solve.

However, the BallMatrix forward substitution is **~660× slower** than plain BigFloat
triangular solve at this scale, making it impractical for production use.

### Test setup

- Matrix: 513×513 GKW operator Galerkin projection (K=512)
- Precision: 1024 bits (≈308 decimal digits)
- Schur residual: 2.48×10⁻³⁰⁷
- Comparison: direct BigFloat triangular solve vs `compute_spectral_coefficient`

### Results

| j | ℓ_j(1) direct | ℓ_j(1) Miyajima | Miyajima radius | difference | direct time | Miyajima time |
|---|---|---|---|---|---|---|
| 1 | +8.32940370215781e-01 | +8.32940370215781e-01 | 1.44e-306 | 0.00e+00 | ~3s | 1986s |
| 2 | +4.51205768373325e-01 | +4.51205768373325e-01 | 7.32e-307 | 4.17e-308 | ~3s | 1999s |

**Correctness**: Perfect agreement — differences are well within the Miyajima enclosure radius.

**Radii comparison**:
- Miyajima enclosure radius: ~10⁻³⁰⁶ (tracking all rounding in forward substitution)
- Schur perturbation-only bound: ~10⁻¹⁶² (used by the direct approach)

The Miyajima bound is 144 orders of magnitude tighter, but both are astronomically small
compared to the spectral coefficients (~10⁻¹).

### Performance

| Method | Time per eigenvalue | Bottleneck |
|---|---|---|
| Direct BigFloat `\` | ~3s | O(n²) BigFloat triangular solve |
| `compute_spectral_coefficient` | ~33 min | O(n²) BallMatrix forward substitution |

The ~660× slowdown comes from BallMatrix arithmetic overhead: each Ball operation involves
directed rounding (`setrounding(BigFloat, RoundUp/Down)`) for both center and radius, and at
1024-bit precision each BigFloat operation is expensive. For n=512, the forward substitution
does ~130K Ball multiply-add operations.

### Suggestion

For practical use at n ≥ 500 with high-precision BigFloat, consider:

1. **Hybrid approach**: Compute the approximate solution via plain BigFloat triangular solve
   (fast), then verify with a single BallMatrix residual computation (one matrix-vector
   product in Ball arithmetic). This would give a rigorous enclosure in O(n²) Ball ops
   for the residual instead of O(n²) Ball ops for the full solve.

2. **Batched directed rounding**: Instead of `setrounding` per operation, accumulate
   intermediate results and round once per row/column. This could significantly reduce
   the overhead of directed rounding context switches.

3. **Lazy Ball evaluation**: For triangular solves where the intermediate precision vastly
   exceeds the final radius, compute in plain BigFloat and inflate the radius by a
   backward-error bound at the end.

### History

The original `triangular_sylvester_miyajima_enclosure` failed with `∥S_A∥_∞ must be < 1`
because it decomposed the 512×512 T₂₂^H block into eigenvectors, which was ill-conditioned
(eigenvalue dynamic range ~10²¹). The fix correctly replaces eigenvector decomposition with
direct triangular solves via `forward_substitution(::BallMatrix, ::BallVector)`.

---

## 2. `BallMatrix(::Matrix{ArbComplex})` silently truncates to Float64

### Summary

`BallMatrix(M_arb)` where `M_arb::Matrix{ArbComplex{P}}` silently converts P-bit Arb
midpoints to 53-bit Float64, losing ~(P−53) bits of precision. The conversion error
is tracked in the radius (mathematically valid), but the ball has unnecessarily large
radius — the center carries only Float64 accuracy.

### Affected code

```
ext/ArbNumericsExt.jl:97
function BallArithmetic.BallMatrix(A::AbstractMatrix{ArbNumerics.ArbComplex{P}}) where {P}
    mid = Array{ComplexF64}(undef, dims)   # <-- truncation
    rad = Array{Float64}(undef, dims)
```

Same issue for `BallMatrix(::AbstractMatrix{ArbReal})` (line 77).

### Impact

For the GKW operator at K=256 with 512-bit Arb precision:
- `BallMatrix(M_arb)`: radii ~ 10⁻¹⁶ (dominated by Float64 conversion error)
- `BallMatrix(BigFloat, M_arb)`: radii ~ 10⁻¹⁵⁴ (only Arb computation uncertainty)

Factor of 10¹³⁸ in precision lost silently.

### Suggested fix

**Option A (minimal):** Warn when `P > 64`.
**Option B (better):** Auto-dispatch to `BallMatrix(BigFloat, A)` when `P > 64`.
**Option C (safest):** Deprecate bare `BallMatrix(M_arb)`, require explicit type parameter.

---

## 3. `bound_res_original` throws `DomainError` for large resolvent

### Summary

`run_certification` throws an uncaught `DomainError` from `bound_res_original` when the
Schur-based pseudospectral resolvent `l2pseudo` is large relative to the Schur error
`epsilon`. The denominator `1 - 2·epsilon·(1+epsilon²)·l2pseudo` becomes negative,
causing a crash instead of graceful failure.

### Root cause

```julia
epsilon ~ 1.12e-13  (reasonable for 225×225 Float64 Schur)
l2pseudo ~ 9.1e13   (large: eigenvalues close to certification circle)
denominator ~ 1 - 2 * 1.12e-13 * 9.1e13 ~ 1 - 20.4 ~ -19.4
```

Mathematically expected when Schur perturbation is comparable to the spectral gap,
but the function should return `Inf` (failure indicator) instead of throwing.

### Context

Arises when certifying the resolvent of a sub-block T22 (225×225) from a block Schur
of the K=256 GKW matrix. The T22 block has eigenvalues spanning ~10⁻¹⁴ to ~10⁻⁷⁷,
and the certification circle passes close to the smallest eigenvalues.

### Suggested fix

```julia
if inf(denominator) <= 0
    return Inf  # bound not computable — caller can fall back to direct svdbox
end
```
