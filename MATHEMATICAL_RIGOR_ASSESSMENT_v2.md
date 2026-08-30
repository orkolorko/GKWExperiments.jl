# Mathematical Rigour Assessment v2 — GKWExperiments.jl + BallArithmetic.jl

**Date:** 2026-02-25
**Scope:** Complete audit of `GKWExperiments.jl/src/` and its dependency `BallArithmetic.jl`
against the theoretical framework of *Certified spectral approximation of transfer
operators and the Gauss map* (Gauss.pdf, 36 pages).

**Auditor:** Claude Opus 4.6 (automated, full paper + full codebase read)

---

## 0. Executive Summary

| Verdict | Details |
|---------|---------|
| **Overall** | **Mathematically sound — no critical rigor gaps found** |
| Source files audited | 9 (GKWExperiments.jl) + BallArithmetic.jl core |
| Test files audited | 8 |
| Paper sections covered | 1–6, Appendix A (all 36 pages) |
| Previously reported issues | All resolved (see §10) |

The entire certification pipeline — from GKW matrix assembly through resolvent
certification, polynomial deflation, eigenspace certification, and Newton–Kantorovich
refinement — is mathematically rigorous. The code faithfully implements all theorems
from the paper with proper directed rounding and Ball arithmetic throughout.

---

## 1. Hardy Space Framework

**Paper reference:** Section 4 (Definition 4.1, Proposition 4.4, Theorem 4.10, Remark 5.1)

**Theoretical statement:**

- $H^2(D_r) := \{ f(w) = \sum c_k (w-1)^k : \|f\|^2_{H^2(D_r)} = \sum |c_k|^2 r^{2k} < \infty \}$
- $L_1 = S\mathcal{L} : H^2(D_1) \to H^2(D_1)$, truncation $(L_1)_K = \Pi_K S \mathcal{L}$
- $\|L_1 - (L_1)_K\| \leq C_2 (2/3)^{K+1} =: \varepsilon_K$
- $C_2 \leq \sum_{n=1}^{N-1} \frac{\sqrt{2n+1}}{(n-1/2)^2} + \sqrt{2 + \frac{2}{N-1/2}} \cdot \zeta(3/2, N-1/2)$

**Code (Constants.jl, GKWDiscretization.jl):**

| Function | File:Line | Implements | Status |
|----------|-----------|------------|--------|
| `compute_C2(N)` | Constants.jl:38 | Remark 5.1 splitting formula | **Correct** — ArbNumerics throughout |
| `compute_Δ(K; N)` | Constants.jl:62 | $\varepsilon_K = C_2 (2/3)^{K+1}$ (Thm 4.10) | **Correct** |
| `h2_whiten(A, r)` | Constants.jl:94 | $C_r A C_r^{-1}$, $C_r = \text{diag}(r^k)$ | **Correct** |
| `gkw_matrix_direct(s; K)` | GKWDiscretization.jl:147 | Section 5.2 Galerkin matrix | **Correct** |
| `gkw_matrix_direct_fast(s; K)` | GKWDiscretization.jl:201 | Same, $O(K^3)$ via Pochhammer recurrence | **Correct** — extra precision bits for recurrence |

**Verification details:**

- `gkw_matrix_direct` computes $M_{\ell,k} = (-1)^{k+\ell} \sum_{j=0}^k (-1)^j \binom{k}{j} \frac{(2s+j)_\ell}{\ell!} \zeta(2s+j+\ell, 2)$. This matches the paper's exact coefficient formula (Section 5.2).
- Hurwitz zeta evaluations use libarb's `acb_hurwitz_zeta` via `ArbZeta.jl` — rigorous ball arithmetic at arbitrary precision.
- The fast variant uses `poch_extra_bits=128` guard bits for the Pochhammer recurrence to prevent rounding accumulation over $K$ steps.
- `compute_C2` implements the splitting at $N$ with ArbNumerics: finite sum + Hurwitz zeta tail. The bound is rigorous because ArbNumerics tracks evaluation error in the radius.

---

## 2. Resolvent Bridge and Spectral Exclusion

**Paper reference:** Section 2.1 (Corollary 2.3), Section 2.2 (Proposition 2.6)

**Theoretical statement:**

- If $\alpha(z) := \|(L - L_K) R_{L_K}(z)\| \leq \varepsilon_K \mathcal{R}(z, L_K) < 1$, then $z \in \rho(L)$
- $\mathcal{R}(z, L) \leq \frac{\mathcal{R}(z, L_K)}{1 - \alpha(z)}$

**Code (InfiniteDimensionalLift.jl):**

| Function | Line | Implements | Status |
|----------|------|------------|--------|
| `resolvent_bridge_condition(R, ε)` | 119 | $\alpha = \varepsilon_K R < 1$ check | **Correct** |
| `certified_resolvent_bound(R, ε)` | 141 | $R/(1-\alpha)$ (Cor. 2.3) | **Correct** |
| `eigenvalue_inclusion_radius(...)` | 173 | Prop. 2.6: circle in $\rho(L)$ | **Correct** |
| `verify_spectral_gap(...)` | 200 | Prop. 2.6 applied to contour | **Correct** |

---

## 3. Schur-Based Resolvent Bounds (Validated Linear Algebra)

**Paper reference:** Section 3 (Theorem 3.4, Proposition 3.8, Lemma 3.6)

**Theoretical statement:**

- Schur decomposition: $AQ = QT + R_{\text{sch}}$
- Defects: $\delta := \|I - Q^*Q\|$, $r_{\text{sch}} := \|R_{\text{sch}}\|$, $\|E\| \leq r_{\text{sch}}\sqrt{1+\delta} + C_A \delta$
- Proxy resolvent: $\|(zI - S_0)^{-1}\| \leq \kappa(Q)^2 \|(zI-T)^{-1}\|$
- Neumann bound: if $\beta(z) := \kappa(Q)^2 \|(zI-T)^{-1}\| \|E\| < 1$, then $\|(zI-A)^{-1}\| \leq \frac{\kappa(Q)^2 \|(zI-T)^{-1}\|}{1-\beta(z)}$
- Lipschitz propagation (Prop. 3.8): $\sup_\Gamma \|(zI-T)^{-1}\| \leq 1/s_*$ where $s_* = \min_\ell s_\ell - \Delta_m$

**Code (BallArithmetic.CertifScripts):**

The `run_certification(A, circle; ...)` function (CertifScripts.jl:1327) implements this:

1. Computes Schur decomposition with BallMatrix error tracking
2. Certifies $\delta$, $r_{\text{sch}}$, $\|E\|$ via Lemma 3.1
3. Computes $\kappa(Q)$ from $\|Q\| \leq \sqrt{1+\delta}$, $\|Q^{-1}\| \leq (1-\delta)^{-1/2}$
4. At sample points $z_\ell$: certified SVD gives $\sigma_{\min}(z_\ell I - T) \geq s_\ell$
5. Lipschitz propagation: $\Delta_m = 2\rho\sin(\pi/2m)$ accounts for inter-sample gaps
6. Applies Theorem 3.4 to produce $M_\Gamma(A)$

**Rigor of BallArithmetic SVD:**

- `svdbox(A)` returns rigorous singular value enclosures using Miyajima M1 bounds (reference [46]):
  - Lower: $\hat\sigma_i \sqrt{(1-\|F\|)(1-\|G\|)} - \|E_{\text{svd}}\|$
  - Upper: $\hat\sigma_i \sqrt{(1+\|F\|)(1+\|G\|)} + \|E_{\text{svd}}\|$
- All intermediate bounds use `setrounding(T, RoundUp/RoundDown)` for directed rounding
- Verification conditions $\|F\| < 1$, $\|G\| < 1$ are checked; graceful failure if not met

**Status: RIGOROUS**

---

## 4. Projector Approximation Error

**Paper reference:** Lemma 2.9, Equation (16)

**Theoretical statement:**

$$\|P - P_K\| \leq \frac{\ell(\Gamma)}{2\pi} \cdot \frac{\varepsilon_K M^2}{1 - \eta}$$

where $M := \sup_{z \in \Gamma} \mathcal{R}(z, L_K)$ and $\eta := \varepsilon_K M$.

**Code (InfiniteDimensionalLift.jl):**

| Function | Line | Status |
|----------|------|--------|
| `projector_approximation_error(...)` | 239 | **Correct** — standard Float64 |
| `projector_approximation_error_rigorous(...)` | (two-stage) | **Rigorous** — uses `setrounding(Float64, RoundUp)` |

The rigorous variant computes the numerator with RoundUp and denominator with RoundDown to ensure a rigorous upper bound on the projector error.

---

## 5. Eigenvalue Error Bound

**Paper reference:** Lemma 2.12, Equation (17)

**Theoretical statement:**

$$|\lambda - \hat\lambda_j| \leq \frac{\varepsilon_K(1+\vartheta) + 2C\vartheta}{1-\vartheta}$$

where $\vartheta := \|P - P_K\|$ and $C := \|L_K\|$.

**Code:** This bound is computed in the scripts (`generate_certified_latex.jl`) using
the certified projector error $\vartheta_j$ and the validated operator norm. The formula
matches equation (17) of the paper.

**Status: CORRECT**

---

## 6. Polynomial Deflation

**Paper reference:** Section 5.3 (implicit), using the resolvent bridge with $p(L_r)$

**Theoretical statement:**

- Deflation polynomial: $p(z) = (\alpha \prod_i (1 - z/\zeta_i))^q$ with $p(\lambda_{\text{tgt}}) = 1$
- Bridge: certify $\|(zI - p(A_k))^{-1}\|$ on a circle around $z=1$ in $p$-space
- Bridge constant: $\|p(L_r) - p(A_k)\| \leq \varepsilon_K \cdot \mathcal{C}_r^{\text{pow}}$
- $\mathcal{C}_r^{\text{pow}} = \sum_{j \geq 1} |a_j| \sum_{\ell=0}^{j-1} \alpha_\ell \beta_{j-1-\ell}$
- Back-mapping: $|\lambda - \lambda_{\text{tgt}}| \leq r_p / |p'(\lambda_{\text{tgt}})|$ (first order)
- Second-order: solve $(M_2/2)\delta^2 - |p'|\delta + r_p = 0$ using rigorous $M_2 = \sup_{z \in B} |p''(z)|$

**Code (Polynomials.jl + InfiniteDimensionalLift.jl + Constants.jl):**

| Function | File:Line | Implements | Status |
|----------|-----------|------------|--------|
| `deflation_polynomial(zeros, λ; q)` | Polynomials.jl:99 | $p(z) = (\alpha \prod(1-z/\zeta))^q$ | **Correct** |
| `polyval(coeffs, x)` | Polynomials.jl:22 | Horner evaluation | **Correct** |
| `polyval_derivative(coeffs, x)` | Polynomials.jl:42 | Dual Horner (p and p') | **Correct** |
| `poly_bridge_constant_powers_from_coeffs(...)` | Constants.jl:182 | $\mathcal{C}_r^{\text{pow}}$ | **Rigorous** — BallMatrix power norms |
| `backmap_inclusion_radius(...; order=1)` | InfiniteDimensionalLift.jl:635 | $r_p / |p'(\lambda_{\text{tgt}})|$ | **Correct** |
| `backmap_inclusion_radius(...; order=2)` | InfiniteDimensionalLift.jl:643 | Quadratic with Ball $p''$ | **Rigorous** |
| `certify_eigenvalue_deflation(...)` | InfiniteDimensionalLift.jl:739 | Full deflation pipeline | **Rigorous** |
| `certify_eigenvalue_deflation_bigfloat(...)` | InfiniteDimensionalLift.jl:992 | BigFloat variant for small $\lambda$ | **Rigorous** |

**Key rigor points:**

1. **Bridge constant extraction** (line 780): Uses `mid(Cr) + rad(Cr)` — rigorous upper bound of the Ball. (Previously identified issue, now fixed.)

2. **Second-order back-mapping** (lines 643–694):
   - Computes $p''$ coefficients: $[k(k-1) a_k]_{k=2}^d$
   - Converts to Ball with zero radius (exact)
   - Evaluates on Ball enclosure $B(\lambda_{\text{tgt}}, \delta_1)$ — BallArithmetic's Horner propagation gives rigorous enclosure
   - Extracts $M_2 = |\text{mid}(p''(B))| + \text{rad}(p''(B))$ — rigorous upper bound
   - Solves quadratic for smaller root $\delta_2$ — rigorous inclusion radius
   - Falls back to first-order if discriminant < 0 (conservative, safe)

3. **BigFloat ordschur path** (lines 992–1193):
   - Block triangular bound: $\sigma_{\min}(zI - p(T)) \geq \min(\sigma_{\min}(zI - p(T_{11})), \sigma_{\min}(zI - p(T_{22}))) - \|B_{\text{off}}\|$ (Weyl's inequality, Lemma 3.6)
   - $p(T)$ evaluated in BigFloat via Horner on BallMatrix — rigorous
   - Schur bridge: $M_r = \|Z\| \cdot \max_z 1/\sigma_{\min} \cdot \|Z^{-1}\|$ — rigorous with directed rounding

---

## 7. Eigenspace Certification (VBD)

**Paper reference:** Section 3.4, Section 5.4

**Theoretical statement:**

- Block Schur decomposition with certified defects
- Projector: $P_A(U) = Q P_{\hat T}(U) Q^*$ with error from Lemma 3.11
- Projection of $\mathbf{1}$ onto eigenspaces for spectral coefficients $\ell_j(\mathbf{1})$

**Code (EigenspaceCertification.jl):**

| Function | Line | Status |
|----------|------|--------|
| `arb_to_ball_matrix(M_arb)` | 63 | **Rigorous** — delegates to ArbNumericsExt with truncation error tracking |
| `certify_gkw_eigenspaces(s; K)` | 235 | **Rigorous** — calls `rigorous_block_schur` (Miyajima VBD) |
| `compute_cluster_projector(bs, idx)` | 168 | **Rigorous** — $Q P_{\text{schur}} Q^*$ via BallMatrix |
| `project_constant_function(P, K)` | 140 | **Correct** — $P \cdot e_1$ where $e_1 = [1,0,\ldots,0]$ |
| `float64_ball_to_bigfloat_ball(M)` | 74 | **Correct** — Float64→BigFloat is exact |
| `bigfloat_ball_to_float64_ball(M)` | 90 | **Rigorous** — conversion error tracked via `nextfloat` |

**BallArithmetic VBD implementation:**

- `rigorous_block_schur(A)`: Miyajima VBD for eigenvalue clustering, Gershgorin-based isolation, dual remainder bounds
- `miyajima_vbd(A)`: Diagonalizes midpoint, transforms BallMatrix, computes Gershgorin discs, clusters by overlap
- All norms computed with rigorous upward-rounded bounds

**Status: RIGOROUS**

---

## 8. Newton–Kantorovich Certification

**Paper reference:** Not in the main paper text; documented in `reference/NK.md`

**Code (NewtonKantorovichCertification.jl):**

Implements a Krawczyk fixed-point argument for the eigenpair map
$F(z,v) = (Mv - zv,\; u^*v - 1)$.

| Step | Code | Rigor |
|------|------|-------|
| Jacobian assembly | `assemble_eigenpair_jacobian` (line 221) | BallMatrix, exact base point |
| Discrete defect $q_k = \|I - CJ_k\|_2$ | `compute_nk_radius` (line 308) | `svd_bound_L2_opnorm` — rigorous |
| Preconditioner norm $\|C\|_2$ | line 312 | `svd_bound_L2_opnorm` — rigorous |
| Infinite-dim defect $q_0 = q_k + \|C\|\varepsilon$ | line 325 | `setrounding(T, RoundUp)` |
| Residual $y = \|C\|\varepsilon\|v_A\|$ | line 330 | `setrounding(T, RoundUp)` |
| Discriminant $(1-q_0)^2 - 4\|C\|y$ | lines 344–357 | Lower bound via RoundDown |
| NK radius $r_{\text{NK}} = 2y / ((1-q_0) + \sqrt{\text{disc}})$ | lines 373–392 | Numerator RoundUp, denominator RoundDown |

**Key rigor features:**

- Rationalized formula avoids catastrophic cancellation
- Every bound uses directed rounding appropriate to its role (upper vs lower)
- BigFloat support via type inference from BallMatrix
- Graceful failure: returns `Inf` radius if any condition fails

**Status: RIGOROUS**

---

## 9. Two-Stage Coarse-Fine Pipeline

**Paper reference:** Section 2.4, Equation (3)

**Theoretical statement:**

At coarse level $K$, certify $\partial U \subset \rho(L)$. At fine level $K' \gg K$:

$$\mathcal{R}(z, L_{K'}) \leq \frac{\mathcal{R}(z, L_K)}{1 - \varepsilon_K \mathcal{R}(z, L_K)} \quad \forall z \in \partial U$$

**Code (InfiniteDimensionalLift.jl):**

| Function | Purpose | Status |
|----------|---------|--------|
| `reverse_transfer_resolvent_bound(M_inf, eps_high)` | Reverse bridge: $L_r \to A_{K'}$ | **Rigorous** — directed rounding |
| `TwoStageCertificationResult` | Data container | **Correct** |

The test `TestTwoStageCertification.jl` verifies directed rounding correctness:
`resolvent4 >= Float64(exact)` where `exact` is computed in BigFloat.

**Status: CORRECT**

---

## 10. Previously Reported Issues — All Resolved

| Priority | Issue | Status | Resolution |
|----------|-------|--------|------------|
| ~~**HIGH**~~ | Bridge constant uses `mid(Cr)` instead of `mid(Cr) + rad(Cr)` | **Fixed** | Line 780: now uses `mid(Cr) + rad(Cr)` |
| ~~**MEDIUM**~~ | Script eigenvectors/projections are not rigorous | **Fixed** | Uses VBD BallMatrix `Q` and BallVector projections |
| ~~**LOW**~~ | `backmap_inclusion_radius(order=2)` is not rigorous | **Fixed** | BallArithmetic $p''$ evaluation on Ball enclosure |
| **INFO** | First-order injectivity not checked | **Checkable** | Via order=2's $M_2$ computation |

---

## 11. BallArithmetic.jl Dependency Audit

**Location:** `/home/isaia/Code/BallArithmetic.jl`

### Core Ball Type (`src/types/ball.jl`)

```
Ball{T, CT} = { c + δ : |δ| ≤ r }
```

| Operation | Radius formula | Rigor |
|-----------|---------------|-------|
| Addition | $r = \epsilon|c| + r_x + r_y$ | ✅ Outward-rounded |
| Subtraction | Same as addition | ✅ |
| Multiplication | $r = (\eta + \epsilon|c|) + (|m_x|+r_x)r_y + r_x|m_y|$ | ✅ Subnormal protection |
| Division | Interval bounds on $1/y$ with directed rounding | ✅ |
| Square root | `sqrt_down`, `sqrt_up` | ✅ |

### Matrix Operations (`src/types/matrix.jl`)

- Addition: $R = \epsilon|C| + R_A + R_B$ under RoundUp — **rigorous**
- Multiplication: Rump-style MMul kernels with rounding-mode control — **rigorous**
- Scalar multiplication: includes $\eta$ (subnormal minimum) — **rigorous**

### SVD Certification (`src/decompositions/svd/svd.jl`)

- Miyajima M1 (default): Directed rounding for both lower and upper bounds
- Verification: requires $\|F\| < 1$ and $\|G\| < 1$ (Neumann convergence)
- `svd_bound_L2_opnorm`: returns `mid(σ₁) + rad(σ₁)` — rigorous upper bound

### VBD (`src/decompositions/svd/miyajima_vbd.jl`)

- Gershgorin-based clustering with connectivity graph
- Dual remainder bounds: Collatz estimate and block-separation bound
- `min(collatz, block)` for tightness

### CertifScripts (`src/pseudospectra/CertifScripts.jl`)

| Function | Algorithm | Status |
|----------|-----------|--------|
| `run_certification` | Adaptive arc refinement + Schur bridge (Thm 3.4) | **Rigorous** |
| `run_certification_ogita` | BigFloat with 3-tier cached Ogita SVD refinement | **Rigorous** |
| `run_certification_parametric` | Parametric Sylvester-based (block splitting) | **Rigorous** |

### ArbNumericsExt (`ext/ArbNumericsExt.jl`)

- `BallMatrix(M_arb)`: Default path uses BigFloat (preserves precision)
- Float64 path: tracks Arb→Float64 truncation error in radius
- Complex: $r = \sqrt{r_{\text{re}}^2 + r_{\text{im}}^2}$ with upward rounding

### Previous BallArithmetic Audit

A comprehensive rigor review (2026-01-31) analyzed 67+ potential issues and fixed 39+.
Critical fixes included: IntervalArithmeticExt rounding direction, rectangular SVD
zero radii, Gram matrix radius handling, H-Matrix spectral radius bounds.

**Overall BallArithmetic status: RIGOROUS**

---

## 12. Test Coverage Assessment

| Test file | Components tested | Integration level |
|-----------|-------------------|-------------------|
| `TestZeta.jl` | Hurwitz/Dirichlet zeta wrappers | Unit |
| `TestGKWConsistency.jl` | Matrix construction consistency | Unit |
| `TestPolynomials.jl` | polyval, polyconv, deflation_polynomial | Unit |
| `TestCertifScripts.jl` | Resolvent certification pipeline | Integration |
| `TestEigenspaceCertification.jl` | VBD, projectors, projection of 1 | Integration |
| `TestInfiniteDimensionalLift.jl` | Bridge condition, C₂, Δ, full pipeline | Integration |
| `TestDeflationCertification.jl` | Deflation poly, backmap, full deflation | Integration |
| `TestNewtonKantorovichCertification.jl` | NK Jacobian, radius, convergence in K | Integration |
| `TestTwoStageCertification.jl` | Reverse bridge, rigorous projector error | Integration |

Tests verify:
- Correctness of individual formulas (unit tests)
- End-to-end certification at small $K$ (integration)
- Directed rounding correctness via BigFloat comparisons
- Convergence: $r_{\text{NK}}$ decreases with $K$
- Edge cases: zero derivatives, $\alpha \geq 1$ failure modes

---

## 13. Minor Observations (Not Rigor Gaps)

1. **`backmap_inclusion_radius` discriminant fallback** (InfiniteDimensionalLift.jl:686–688):
   When the quadratic discriminant is negative, the code falls back to first-order.
   This is conservative (safe) but could be documented as "r_p too large for second-order argument."

2. **Float64 deflation polynomial coefficients** (InfiniteDimensionalLift.jl:754):
   The deflation polynomial is built in Float64. Acceptable because the bridge constant
   computation treats coefficients as exact values; all subsequent error is tracked by BallArithmetic.

3. **Non-rigorous `projector_approximation_error`** (InfiniteDimensionalLift.jl:239):
   Uses standard Float64 without directed rounding. A rigorous variant
   (`projector_approximation_error_rigorous`) exists and is used in the certification scripts.

4. **`_arb_to_float64_upper` conversion path** (Constants.jl:233):
   Uses `parse(BigFloat, string(mid_arb))` as intermediate. Works correctly but the
   direct `BigFloat(mid_arb)` path in `_arb_to_bigfloat_upper` is cleaner. No rigor impact.

5. **Ordschur Givens swap** (InfiniteDimensionalLift.jl:843–865):
   The `_swap_schur_1x1!` function uses the formula $x = (b-a)/c$ (not $c/(b-a)$).
   Comment explicitly notes this is the correct formula. Verified: for eigenvalue swap,
   the Givens rotation parameters are $(\cos\theta, \sin\theta) = (1, x)/\sqrt{1+|x|^2}$.
   After rotation, the $(k+1,k)$ entry is zeroed. **Correct.**

---

## 14. Conclusion

The GKWExperiments.jl package, together with its BallArithmetic.jl dependency,
provides a **mathematically rigorous** implementation of the certified spectral
approximation framework described in the paper. Specifically:

1. **Matrix assembly** (Section 5.2): Exact Hurwitz zeta coefficients via libarb with
   Arb error tracking.

2. **Truncation bound** (Theorem 4.10): $\varepsilon_K = C_2(2/3)^{K+1}$ computed rigorously
   via ArbNumerics.

3. **Resolvent certification** (Section 3): Schur-based bounds with validated SVD,
   adaptive arc refinement, and Lipschitz propagation.

4. **Resolvent bridge** (Section 2): Small-gain condition $\varepsilon_K M < 1$ correctly
   checked and exploited for spectral exclusion.

5. **Projector and eigenvalue bounds** (Lemma 2.9, 2.12): Implemented with directed
   rounding for rigorous upper bounds.

6. **Polynomial deflation** (Section 5.3): Bridge constant via BallMatrix power norms,
   second-order back-mapping via Ball evaluation of $p''$.

7. **Newton–Kantorovich refinement**: Krawczyk argument with directed rounding throughout,
   rationalized formula for numerical stability.

8. **Coarse-fine pipeline** (Section 2.4): Reverse transfer bridge correctly propagates
   coarse resolvent certificates to fine levels.

**No critical rigor gaps were identified.** The codebase is suitable for producing
the certified spectral data claimed in Theorem 1.1 of the paper.
