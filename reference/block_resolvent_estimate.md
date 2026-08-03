# Block Resolvent Estimate via Schur Complement

## Setting

Given a Schur-ordered upper triangular matrix $T \in \mathbb{C}^{n \times n}$ with eigenvalue $\lambda_j$ at position $(1,1)$, we want to bound $\sigma_{\min}(zI - T)$ for $z$ on a circle $\Gamma_j$ of radius $\rho$ centered at $\lambda_j$.

Partition $T$ after the first $k$ eigenvalues (those closest to $\lambda_j$):

$$
T = \begin{pmatrix} T_{11} & T_{12} \\ 0 & T_{22} \end{pmatrix}, \quad
T_{11} \in \mathbb{C}^{k \times k}, \quad T_{22} \in \mathbb{C}^{(n-k) \times (n-k)}
$$

where $T_{11}$ contains eigenvalues near $\lambda_j$ and $T_{22}$ contains eigenvalues far from $\lambda_j$.

## Step 1: Weyl splitting

Write $zI - T$ as a block-diagonal plus off-diagonal coupling:

$$
zI - T = \underbrace{\begin{pmatrix} zI - T_{11} & 0 \\ 0 & zI - T_{22} \end{pmatrix}}_{M(z)}
+ \underbrace{\begin{pmatrix} 0 & -T_{12} \\ 0 & 0 \end{pmatrix}}_{E}
$$

By Weyl's singular value perturbation inequality:

$$
\sigma_{\min}(zI - T) \geq \sigma_{\min}(M(z)) - \|E\|_2
= \min\bigl(\sigma_{\min}(zI - T_{11}),\; \sigma_{\min}(zI - T_{22})\bigr) - \|T_{12}\|_2
$$

This is the **key inequality**. The coupling cost $\|T_{12}\|_2$ is computed once (rigorously, via `upper_bound_L2_opnorm`).

## Step 2: $\sigma_{\min}(zI - T_{11})$ — BigFloat at one point + Lipschitz

Since $T_{11}$ is small ($k \times k$, typically $k = 1$ or $k \leq 5$), we can afford a BigFloat SVD.

**Compute at one point**: Choose $z_0 = \lambda_j + \rho$ (or any point on $\Gamma_j$). Compute $\sigma_{\min}(z_0 I - T_{11})$ rigorously in BigFloat.

**Extend to all $z \in \Gamma_j$** via the Lipschitz property of $\sigma_{\min}$:

$$
\bigl|\sigma_{\min}(zI - A) - \sigma_{\min}(wI - A)\bigr| \leq \|z - w\| \cdot \|I\|_2 = |z - w|
$$

For $z, z_0$ both on a circle of radius $\rho$ centered at $\lambda_j$:

$$
|z - z_0| \leq 2\rho
$$

Therefore:

$$
\sigma_{\min}(zI - T_{11}) \geq \sigma_{\min}(z_0 I - T_{11}) - 2\rho, \quad \forall z \in \Gamma_j
$$

**Tighter bound (multiple sample points)**: If we compute at $m$ equally-spaced points $z_0, z_1, \ldots, z_{m-1}$ on $\Gamma_j$, the maximum distance to the nearest sample point is $\rho \sin(\pi / m)$, so:

$$
\sigma_{\min}(zI - T_{11}) \geq \min_{i=0}^{m-1} \sigma_{\min}(z_i I - T_{11}) - \rho \sin(\pi/m)
$$

For $k = 1$ (single eigenvalue), $z_0 I - T_{11} = z_0 - \lambda_j$ is a scalar, so $\sigma_{\min} = |z_0 - \lambda_j| = \rho$, and the bound becomes $\rho - 2\rho < 0$ — useless. This means **$T_{11}$ should include at least the nearest neighbors of $\lambda_j$** so that $\sigma_{\min}$ at the sample point is meaningfully larger than $2\rho$.

Alternatively, for $k = 1$ with one sample point, we need the circle to be small enough that:
$$
\sigma_{\min}(z_0 I - T_{11}) > 2\rho + \|T_{12}\|_2
$$
which requires $T_{11}$ to contain enough eigenvalues that the smallest singular value at $z_0$ significantly exceeds $\rho$.

## Step 3: $\sigma_{\min}(zI - T_{22})$ — Float64 SVD

Since eigenvalues of $T_{22}$ are far from $\Gamma_j$, the matrix $zI - T_{22}$ is well-conditioned. We compute $\sigma_{\min}(zI - T_{22})$ using Float64 SVD at each sample point $z_i$ on $\Gamma_j$.

**Rigorous bound**: Let $\tilde\sigma$ be the Float64-computed smallest singular value. The rigorous bound is:

$$
\sigma_{\min}(zI - T_{22}) \geq \tilde\sigma - \|T_{22}^{\text{Float64}} - T_{22}\|_2 - n \cdot \varepsilon_{\text{mach}} \cdot \|zI - T_{22}\|_2
$$

where:
- $\|T_{22}^{\text{Float64}} - T_{22}\|_2$ accounts for BigFloat→Float64 truncation of $T_{22}$ entries
- The second term accounts for backward error of the Float64 SVD algorithm

Since eigenvalues of $T_{22}$ are far from $z$, $\tilde\sigma$ is large (bounded below by the eigenvalue separation minus the off-diagonal norm), so the relative Float64 error is negligible.

**Alternative (no SVD)**: For a triangular matrix, a cheap lower bound is:

$$
\sigma_{\min}(zI - T_{22}) \geq \min_{i} |z - (T_{22})_{ii}| - \|N_{22}\|_2
$$

where $N_{22} = \text{triu}(T_{22}, 1)$ is the strictly upper triangular part. This avoids SVD entirely but is looser.

## Step 4: Combine

For each sample point $z_i$ on $\Gamma_j$:

$$
\sigma_{\min}(z_i I - T) \geq \min\bigl(\sigma_{\min}^{(1)}(z_i),\; \sigma_{\min}^{(2)}(z_i)\bigr) - \|T_{12}\|_2
$$

where $\sigma_{\min}^{(1)}$ is from Step 2 and $\sigma_{\min}^{(2)}$ from Step 3.

The resolvent bound on the circle is:

$$
\max_{z \in \Gamma_j} \|(zI - T)^{-1}\|_2 \leq \frac{1}{\displaystyle\min_{i} \sigma_{\min}(z_i I - T)}
$$

(with the right-hand side rigorously bounded from below via the steps above).

## Comparison with current approach

| | Current (BallArithmetic `run_certification`) | Block resolvent estimate |
|---|---|---|
| **T₁₁ block** | Full Float64 Schur → resolvent bound | BigFloat SVD at $m$ points |
| **T₂₂ block** | Not separated | Float64 SVD at $m$ points (or diagonal bound) |
| **Coupling** | Implicit in full-matrix approach | Explicit $\|T_{12}\|_2$ |
| **Precision** | Float64 throughout | Mixed: BigFloat for T₁₁, Float64 for T₂₂ |
| **Failure mode** | `bound_res_original` DomainError when $\varepsilon \cdot \text{resolvent} > 1/2$ | Graceful: bound is always computable if eigenvalues are separated |

## Cost analysis

Let $n$ be the matrix dimension, $k$ the T₁₁ block size, $m$ the number of circle sample points.

- **T₁₁ BigFloat SVD**: $O(k^3)$ per sample point × $m$ points = $O(mk^3)$ BigFloat ops. For $k \leq 5$, $m = 64$: negligible.
- **T₂₂ Float64 SVD**: $O((n-k)^3)$ per sample × $m$ = $O(m(n-k)^3)$ Float64 ops. For $n = 513$, $m = 64$: fast (~seconds).
- **$\|T_{12}\|_2$**: One-time, $O(k(n-k))$ via `upper_bound_L2_opnorm`.
- **Total**: Dominated by $m$ Float64 SVDs of $(n-k) \times (n-k)$.

## Relation to Ogita/Oishi

This is analogous to the Ogita–Oishi verified eigenvalue bounds, which use:
1. An approximate eigendecomposition (Float64)
2. A small verified correction (high precision)
3. Perturbation theory to combine

Our approach splits the resolvent estimation into:
1. A small block requiring precision (BigFloat SVD of $T_{11}$)
2. A large block where Float64 suffices (SVD of $T_{22}$)
3. A coupling perturbation (Weyl inequality with $\|T_{12}\|_2$)

The key insight is that the resolvent difficulty is concentrated in the small block near the target eigenvalue — the far eigenvalues contribute a large, well-conditioned factor that needs no extra precision.

## Implementation sketch

```julia
function block_resolvent_bound(T_ord, k, rho, num_samples; bigfloat_prec=1024)
    n = size(T_ord, 1)
    T11 = T_ord[1:k, 1:k]
    T12 = T_ord[1:k, k+1:n]
    T22 = T_ord[k+1:n, k+1:n]
    lambda_j = T_ord[1, 1]  # target eigenvalue (after ordschur)

    # Coupling cost (computed once, rigorously)
    T12_norm = upper_bound_L2_opnorm(BallMatrix(T12))

    # Sample points on the circle
    thetas = range(0, 2pi, length=num_samples+1)[1:end-1]
    z_samples = [lambda_j + rho * exp(im * theta) for theta in thetas]

    sigma_min_total = BigFloat(Inf)

    for z in z_samples
        # T11: BigFloat SVD (small block, rigorous)
        M11 = Complex{BigFloat}.(z * I - T11)
        svd11 = svd(M11)
        sigma1 = minimum(real, svd11.S)  # + rigorous SVD error bound

        # T22: Float64 SVD (large block, fast)
        M22_f64 = ComplexF64.(z * I - T22)
        svd22 = svd(M22_f64)
        sigma2 = minimum(svd22.S)
        # ... add Float64 backward error bound ...

        # Combine via Weyl
        sigma_combined = min(sigma1, BigFloat(sigma2)) - T12_norm
        sigma_min_total = min(sigma_min_total, sigma_combined)
    end

    # Lipschitz correction for inter-sample gap (T11 only)
    gap = rho * sin(pi / num_samples)
    sigma_min_total -= gap

    return sigma_min_total  # lower bound on min_{z ∈ Γ} σ_min(zI - T)
end
```
