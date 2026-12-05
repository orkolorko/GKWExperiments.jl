"""
    GKWData

Read the certified spectral data of the GKW operator and run the explorations
of the documentation's "Explore online" page locally, in BigFloat arithmetic.

The data come either from the Harvard Dataverse deposit
[doi:10.7910/DVN/HKM3Y2](https://doi.org/10.7910/DVN/HKM3Y2)
(see [`download_certified_data`](@ref)) or from the files in this repository's
`data/` folder (`load_spectral_data(:repo)`).

The functions return an [`Enclosure`](@ref) `mid ± rad`. With the Dataverse
data the radius is rigorous: it accounts for the enclosures of ``\\lambda_j``,
the Riesz projector errors ``\\vartheta_j = \\|P_j - P_{K,j}\\|``, the
finite-dimensional errors of ``\\ell_j(\\mathbf 1)`` and ``v_j``, the truncation
remainder ``R_N(n)`` ([`tail_bound`](@ref)) and the rounding errors of the
BigFloat evaluation. See [`deviation`](@ref) for the error budget.

The files in this repository's `data/` folder do not contain the projector
and eigenvector errors, so with `load_spectral_data(:repo)` the radius is `NaN`
(midpoints only).
"""
module GKWData

using Downloads

export SpectralData, Enclosure, GKW_DATAVERSE_DOI
export download_certified_data, load_spectral_data
export deviation, distribution_function, partial_distribution, tail_bound
export digit_probability, gauss_kuzmin, power_series, eigenfunction

const GKW_DATAVERSE_DOI = "doi:10.7910/DVN/HKM3Y2"
const DATAVERSE_SERVER = "https://dataverse.harvard.edu"

"Files needed by [`load_spectral_data`](@ref)."
const CORE_FILES = ["gkw_spectral_coefficients_K1024.tsv", "gkw_eigenvectors_K1024.tsv",
                    "gkw_resolvent_certification.tsv", "README.md"]

const REPO_DATA = normpath(joinpath(@__DIR__, "..", "data"))

"""
    SpectralData

Certified spectral data of the GKW operator `L` on ``H^2(D_1)``.

Fields: `lambda`, `lambda_radius`, `ell`, `ell_radius` (vectors over `j`),
`circle_radius` (radius of the excluding circle ``\\Gamma_j``), `proj_error`
(``\\vartheta_j = \\|P_j - P_{K,j}\\|``) and `eigvec_radius` (finite-dimensional
error of ``v_j``); these three are empty for the repository data.
`V` (`V[k+1, j]` is the coefficient of ``(x-1)^k`` in ``v_j``),
`W` (the same for ``\\int_0^x v_j``), the tail constants `rho` and
`prefactor` (so that ``\\|R_N(n)\\| \\le \\mathrm{prefactor} \\cdot \\rho^{n+1}``),
`precision` (bits) and `source` (a description of where the data came from).
"""
struct SpectralData
    lambda::Vector{BigFloat}
    lambda_radius::Vector{BigFloat}
    ell::Vector{BigFloat}
    ell_radius::Vector{BigFloat}
    circle_radius::Vector{BigFloat}
    proj_error::Vector{BigFloat}
    eigvec_radius::Vector{BigFloat}
    V::Matrix{BigFloat}
    W::Matrix{BigFloat}
    rho::BigFloat
    prefactor::BigFloat
    precision::Int
    source::String
end

Base.show(io::IO, d::SpectralData) =
    print(io, "SpectralData(N = ", length(d.lambda), " eigenvalues, ", size(d.V, 1),
          " coefficients per eigenfunction, ", d.precision, " bits; ", d.source, ")")

# ---------------------------------------------------------------------------
# Downloading from Dataverse
# ---------------------------------------------------------------------------

"""
    download_certified_data(dir = joinpath(homedir(), ".gkw-data"); files = CORE_FILES,
                            all = false, force = false) -> dir

Download the certified data from the Harvard Dataverse deposit
$(GKW_DATAVERSE_DOI) into `dir`. Files already present are skipped unless
`force = true`. With `all = true`, every file of the deposit is downloaded,
including the Galerkin matrix and the Schur factors (several hundred MB).

Files are requested in their original format (Dataverse may otherwise serve an
ingested `.tab` version of a `.tsv` file).
"""
function download_certified_data(dir::AbstractString = joinpath(homedir(), ".gkw-data");
                                 files = CORE_FILES, all::Bool = false, force::Bool = false,
                                 server::AbstractString = DATAVERSE_SERVER,
                                 doi::AbstractString = GKW_DATAVERSE_DOI)
    mkpath(dir)
    listing = String(take!(Downloads.download(
        "$server/api/datasets/:persistentId/versions/:latest-published/files?persistentId=$doi",
        IOBuffer())))
    available = dataverse_file_ids(listing)
    isempty(available) && error("could not read the file list of $doi from $server")
    wanted = all ? collect(keys(available)) : collect(files)
    for name in wanted
        haskey(available, name) || (@warn "$name is not in $doi"; continue)
        path = joinpath(dir, name)
        if isfile(path) && !force
            @info "already present: $path"
            continue
        end
        @info "downloading $name"
        Downloads.download("$server/api/access/datafile/$(available[name])?format=original", path)
    end
    return dir
end

# Map file name => Dataverse file id, from the JSON file listing. Each entry
# holds a "dataFile" object with "id" and "filename" (and, for ingested
# tabular files, "originalFileName", which is the name we want).
function dataverse_file_ids(json::AbstractString)
    out = Dict{String,Int}()
    for chunk in split(json, "\"dataFile\"")[2:end]
        id = match(r"\"id\"\s*:\s*(\d+)", chunk)
        name = match(r"\"originalFileName\"\s*:\s*\"([^\"]+)\"", chunk)
        name === nothing && (name = match(r"\"filename\"\s*:\s*\"([^\"]+)\"", chunk))
        (id === nothing || name === nothing) && continue
        out[name.captures[1]] = parse(Int, id.captures[1])
    end
    return out
end

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

datarows(path) = [split(l, '\t') for l in eachline(path)
                  if !startswith(l, '#') && !isempty(strip(l))]

function read_tail(path = joinpath(REPO_DATA, "tail_bound_N50.txt"))
    t = Dict(r[1] => r[2] for r in datarows(path))
    return parse(BigFloat, t["rho_tail"]), parse(BigFloat, t["prefactor"])
end

function integrate_coefficients(V::AbstractMatrix{BigFloat})
    K, N = size(V)
    W = zeros(BigFloat, K + 1, N)
    for j in 1:N, k in 0:K-1
        c = V[k+1, j] / (k + 1)
        W[k+2, j] = c
        W[1, j] -= isodd(k + 1) ? -c : c      # -(-1)^(k+1) c
    end
    return W
end

"""
    load_spectral_data(dir; precision = 2048) -> SpectralData
    load_spectral_data(:repo; precision = 1024) -> SpectralData

Read the certified data. With a directory, read the Dataverse files
`gkw_spectral_coefficients_K1024.tsv`, `gkw_eigenvectors_K1024.tsv` and (if
present) `gkw_resolvent_certification.tsv` from it, as downloaded by
[`download_certified_data`](@ref). With `:repo`, read the files in this
repository's `data/` folder: eigenvalues and ``\\ell_j(\\mathbf 1)`` from the
``K = 1024`` run, eigenfunctions from the ``K = 512`` run (1024-bit).

The tail constants are read from `data/tail_bound_N50.txt` in both cases.
"""
function load_spectral_data(dir::AbstractString; precision::Int = 2048)
    setprecision(BigFloat, precision) do
        rows = datarows(joinpath(dir, "gkw_spectral_coefficients_K1024.tsv"))
        h = rows[1]; rows = rows[2:end]
        col(name) = findfirst(==(name), h)
        getcol(name) = [parse(BigFloat, r[col(name)]) for r in rows]
        lambda, ell = getcol("lambda_j"), getcol("ell_j_1")
        ellr, lamr = getcol("ell_radius"), getcol("eval_encl")
        opt(name) = col(name) === nothing ? BigFloat[] : getcol(name)
        circ, theta, vrad = opt("circle_radius"), opt("proj_error"), opt("eigvec_radius")
        N = length(lambda)

        vrows = datarows(joinpath(dir, "gkw_eigenvectors_K1024.tsv"))[2:end]
        K = maximum(parse(Int, r[2]) for r in vrows) + 1
        V = zeros(BigFloat, K, N)
        for r in vrows
            j, k = parse(Int, r[1]), parse(Int, r[2])
            j <= N && (V[k+1, j] = parse(BigFloat, r[3]))
        end
        rho, pref = read_tail()
        SpectralData(lambda, lamr, ell, ellr, circ, theta, vrad, V, integrate_coefficients(V), rho, pref,
                     precision, "Dataverse $(GKW_DATAVERSE_DOI), files in $dir")
    end
end

function load_spectral_data(src::Symbol; precision::Int = 1024)
    src === :repo || throw(ArgumentError("use a directory or :repo"))
    setprecision(BigFloat, precision) do
        # Columns: j, lambda_j, ell_j(1), ell_radius, sign_certified, eval_encl
        rows = datarows(joinpath(REPO_DATA, "spectral_coefficients_K1024_P2048.txt"))
        lambda = [parse(BigFloat, r[2]) for r in rows]
        ell    = [parse(BigFloat, r[3]) for r in rows]
        ellr   = [parse(BigFloat, r[4]) for r in rows]
        lamr   = [parse(BigFloat, r[6]) for r in rows]
        N = length(lambda)
        vrows = datarows(joinpath(REPO_DATA, "eigenvectors_K512_P1024.txt"))[2:end]
        V = [parse(BigFloat, vrows[k][j+1]) for k in eachindex(vrows), j in 1:N]
        rho, pref = read_tail()
        SpectralData(lambda, lamr, ell, ellr, BigFloat[], BigFloat[], BigFloat[], V,
                     integrate_coefficients(V), rho, pref,
                     precision, "repository data/ (eigenfunctions from K = 512)")
    end
end

# ---------------------------------------------------------------------------
# Enclosures and the error budget
# ---------------------------------------------------------------------------

"""
    Enclosure(mid, rad)

The value `mid ± rad`. `rad` is `NaN` when no rigorous radius is available
(repository data), and `Inf` when the quantity cannot be bounded (``v_j`` at
``x = 0``, on the boundary of ``D_1``).
"""
struct Enclosure
    mid::BigFloat
    rad::BigFloat
end
Base.show(io::IO, e::Enclosure) =
    print(io, e.mid, " ± ", Float64(e.rad, RoundUp))
Base.in(x::Real, e::Enclosure) = abs(x - e.mid) <= e.rad

rigorous(d::SpectralData) = !isempty(d.proj_error) && !isempty(d.eigvec_radius)

function horner(c::AbstractVector, y)
    s = zero(y)
    for k in length(c):-1:1
        s = s * y + c[k]
    end
    return s
end

withprec(f, d::SpectralData) = setprecision(f, BigFloat, d.precision)
big_x(x) = BigFloat(x)   # Rational inputs such as 1//3 are rounded once, at full precision

# Rounding errors: every quantity below is a sum of at most m products of
# stored numbers, each stored with relative error u = 2^-p; the classical
# bound γ_m = m u / (1 - m u) applies to the sum of absolute values. Final
# radii are multiplied by (1 + 2^(20-p)) to cover the rounding of the radius
# computation itself (a few hundred operations on positive numbers).
gamma(m, p) = (u = big(2)^-p; m * u / (1 - m * u))
inflate(r, p) = r * (1 + big(2)^(20 - p))

# sup over x in [0,1] of the norm of f ↦ ∫_0^x f on H^2(D_1): with
# w_k(x) = ((x-1)^{k+1} - (-1)^{k+1})/(k+1), |w_k| ≤ 2/(k+1), so
# |∫_0^x f| ≤ ‖f‖ (Σ_k 4/(k+1)^2)^{1/2} = ‖f‖ · 2π/√6.
c_int() = 2 * big(pi) / sqrt(big(6))

# H^2(D_1) error of λ_j^n P_j 1 against its computed value λ̂^n ℓ̂ v̂.
# P_j 1 = ℓ_j(1) v_j; ‖P_j 1 - P_{K,j} 1‖ ≤ ϑ_j ‖1‖ = ϑ_j, and
# ‖P_{K,j} 1 - ℓ̂ v̂‖ ≤ |ℓ̂| r_v + r_ℓ + r_ℓ r_v with ‖v̂‖ = 1. Then
# |λ^n a - λ̂^n â| ≤ (|λ^n - λ̂^n|)(|â| + e) + |λ̂|^n e, and
# |λ^n - λ̂^n| ≤ (|λ̂| + r_λ)^n - |λ̂|^n.
function mode_error(d::SpectralData, n, j)
    e = d.proj_error[j] + abs(d.ell[j]) * d.eigvec_radius[j] + d.ell_radius[j] * (1 + d.eigvec_radius[j])
    l = abs(d.lambda[j])
    dl = (l + d.lambda_radius[j])^n - l^n
    return dl * (abs(d.ell[j]) + e) + l^n * e
end

"""
    partial_distribution(d, n, x, j0) -> Enclosure

``F_n^{(j_0)}(x) = \\int_0^x \\sum_{j \\ge j_0} \\lambda_j^n \\ell_j(\\mathbf 1) v_j``,
with the remainder ``\\int_0^x R_N(n)`` included in the radius.
"""
function partial_distribution(d::SpectralData, n::Integer, x, j0::Integer)
    withprec(d) do
        p = precision(BigFloat)
        y = big_x(x) - 1
        abs(y) <= 1 || throw(DomainError(x, "x must be in [0, 1]"))
        N, K = length(d.lambda), size(d.W, 1)
        s = zero(BigFloat); absum = zero(BigFloat); err = zero(BigFloat)
        for j in j0:N
            a = d.lambda[j]^n * d.ell[j]
            s += a * horner(view(d.W, :, j), y)
            absum += abs(a) * sum(abs, view(d.W, :, j))
            rigorous(d) && (err += mode_error(d, n, j))
        end
        rigorous(d) || return Enclosure(s, big(NaN))
        rad = c_int() * err + tail_bound(d, n) + gamma(4K + 4N + 4n + 50, p) * absum
        Enclosure(s, inflate(rad, p))
    end
end

"""
    deviation(d, n, x) -> Enclosure

``F_n(x) - \\log_2(1+x) = \\int_0^x \\sum_{j \\ge 2} \\lambda_j^n \\ell_j(\\mathbf 1) v_j + \\int_0^x R_N(n)``,
summed over the modes ``j \\ge 2`` (no cancellation).

**Error budget** (Dataverse data). For each mode, in ``H^2(D_1)``:
``\\|P_j \\mathbf 1 - \\hat\\ell_j \\hat v_j\\| \\le e_j := \\vartheta_j + |\\hat\\ell_j| r_{v,j} + r_{\\ell,j}(1 + r_{v,j})``,
where ``\\vartheta_j = \\|P_j - P_{K,j}\\|`` and ``r_{v,j}``, ``r_{\\ell,j}`` are the
finite-dimensional errors of the computed ``\\hat v_j`` and ``\\hat\\ell_j(\\mathbf 1)``.
With ``|\\lambda_j^n - \\hat\\lambda_j^n| \\le (|\\hat\\lambda_j| + r_{\\lambda,j})^n - |\\hat\\lambda_j|^n =: \\delta_j``,
the ``j``-th term is off by at most ``\\delta_j(|\\hat\\ell_j| + e_j) + |\\hat\\lambda_j|^n e_j``
in ``H^2(D_1)``. Integration from 0 to ``x \\in [0,1]`` has norm at most
``2\\pi/\\sqrt 6`` on ``H^2(D_1)``. To this are added [`tail_bound`](@ref)`(d, n)`
and a bound on the rounding errors of the evaluation.
"""
deviation(d::SpectralData, n::Integer, x) = partial_distribution(d, n, x, 2)

"""
    distribution_function(d, n, x) -> Enclosure

``F_n(x) = \\int_0^x L^n \\mathbf 1``: the distribution function of ``T^n x`` for
``x`` uniform on ``[0,1]`` and ``T`` the Gauss map. The ``j = 1`` term is
``\\log_2(1+x)`` in closed form (``\\lambda_1 = 1`` and
``\\ell_1(\\mathbf 1) v_1 = 1/((1+x)\\ln 2)``). The enclosure is for the
point `BigFloat(x)`.
"""
function distribution_function(d::SpectralData, n::Integer, x)
    withprec(d) do
        dev = deviation(d, n, x)
        # MPFR's log2 is correctly rounded, and 1 + x is exact or rounded once.
        l = log2(1 + big_x(x))
        Enclosure(l + dev.mid, inflate(dev.rad + 4 * eps(l), precision(BigFloat)))
    end
end

"""
    tail_bound(d, n) -> BigFloat

The paper's bound ``\\sqrt{\\pi}\\, C \\rho^{n+1}`` on
``\\sup_{x\\in[0,1]} |\\int_0^x R_N(n)|``.
"""
tail_bound(d::SpectralData, n::Integer) = withprec(d) do
    inflate(sqrt(big(pi)) * d.prefactor * d.rho^(n + 1), precision(BigFloat))
end

"""
    gauss_kuzmin(k) -> BigFloat

The Gauss–Kuzmin law ``\\log_2(1 + 1/(k(k+2)))``.
"""
gauss_kuzmin(k::Integer) = log2(1 + 1 / big(k * (k + 2)))

"""
    digit_probability(d, n, k) -> Enclosure

``\\mathbb P(a_{n+1} = k) = F_n(1/k) - F_n(1/(k+1))`` for ``x`` uniform,
where ``x = [0; a_1, a_2, \\dots]``.
"""
function digit_probability(d::SpectralData, n::Integer, k::Integer)
    withprec(d) do
        a, b = deviation(d, n, 1 // k), deviation(d, n, 1 // (k + 1))
        g = gauss_kuzmin(k)
        # The points 1/k and 1/(k+1) are rounded to BigFloat. F_n has derivative
        # L^n 1 ≤ 2 on [0,1]: 1 ≤ 2 ln 2 · h with h = 1/((1+x) ln 2) invariant,
        # so L^n 1 ≤ 2 ln 2 · h ≤ 2. Each rounding moves F_n by at most 2 ulp.
        r = a.rad + b.rad + 8 * eps(g) + 4 * eps(big(1))
        Enclosure(g + a.mid - b.mid, inflate(r, precision(BigFloat)))
    end
end

"""
    power_series(d, n; tol = 10^-30) -> (coefficients, truncation)

Coefficients of ``F_n(x) = \\sum_k c_k (x-1)^k`` as a vector of
[`Enclosure`](@ref)s for ``k = 0, \\dots, \\mathrm{deg}``, where `deg` is the
smallest degree for which the dropped computed terms add up to at most `tol`
on ``[0,1]``; `truncation` bounds the sum of the moduli of the dropped
terms, including those of the true series beyond the stored ones.

The ``\\log_2(1+x)`` part uses its exact series
``1 + \\sum_{k\\ge1} (-1)^{k+1} (x-1)^k / (k\\, 2^k \\ln 2)``. The ``k``-th
coefficient of ``\\int_0^x f`` is ``f_{k-1}/k`` (for ``k \\ge 1``), so the
``H^2(D_1)`` errors of the modes and of ``R_N(n)`` enter divided by ``k``; the
constant term is bounded with the factor ``\\pi/\\sqrt 6``.
"""
function power_series(d::SpectralData, n::Integer; tol = big(10)^-30)
    withprec(d) do
        p = precision(BigFloat)
        K, N = size(d.W, 1), length(d.lambda)
        c = zeros(BigFloat, K)
        c[1] = 1
        l2 = log(big(2))
        for k in 1:K-1
            c[k+1] = (isodd(k) ? 1 : -1) / (k * big(2)^k * l2)
        end
        absum = zeros(BigFloat, K)
        err = zero(BigFloat)
        for j in 2:N
            a = d.lambda[j]^n * d.ell[j]
            c .+= a .* view(d.W, :, j)
            absum .+= abs(a) .* abs.(view(d.W, :, j))
            rigorous(d) && (err += mode_error(d, n, j))
        end
        deg, acc = K - 1, zero(BigFloat)
        for k in K-1:-1:1
            acc + abs(c[k+1]) > tol && break
            acc += abs(c[k+1])
            deg = k - 1
        end
        if !rigorous(d)
            return (coefficients = [Enclosure(c[k+1], big(NaN)) for k in 0:deg], truncation = acc)
        end
        R = d.prefactor * d.rho^(n + 1)          # ‖R_N(n)‖ in H^2(D_1)
        g = gamma(4N + 50, p)
        rad(k) = inflate((k == 0 ? big(pi) / sqrt(big(6)) : 1 / big(k)) * (err + R) +
                         g * (absum[k+1] + abs(c[k+1])) + 4 * eps(abs(c[k+1]) + big(1) / 2^k), p)
        coeffs = [Enclosure(c[k+1], rad(k)) for k in 0:deg]
        # Dropped terms on [0,1] (|x-1| ≤ 1): the computed ones (acc) and their
        # rounding errors; the errors of the modes and of R_N(n), whose integrated
        # coefficients e_{k-1}/k sum over k > deg to at most ‖e‖ (Σ_{k>deg} 1/k²)^{1/2}
        # ≤ ‖e‖/√deg (Cauchy–Schwarz); and the log2 series beyond the stored degree.
        trunc = acc + (err + R) / sqrt(big(max(deg, 1))) + 2 * big(2)^-(K - 1) +
                g * sum(absum[deg+2:end]; init = zero(BigFloat))
        (coefficients = coeffs, truncation = inflate(trunc, p))
    end
end

"""
    eigenfunction(d, j, x) -> Enclosure

``v_j(x)``, normalised as in the data (unit coefficient vector). The point
evaluation at ``x`` costs a factor ``(1 - (x-1)^2)^{-1/2}`` on the
``H^2(D_1)`` error ``\\|v_j - \\hat v_j\\| \\le 2\\vartheta_j/(1-\\vartheta_j) + r_{v,j}``,
which is infinite at ``x = 0``, on the boundary of ``D_1``.
"""
function eigenfunction(d::SpectralData, j::Integer, x)
    withprec(d) do
        p = precision(BigFloat)
        y = big_x(x) - 1
        v = horner(view(d.V, :, j), y)
        rigorous(d) || return Enclosure(v, big(NaN))
        th = d.proj_error[j]
        e = (th < 1 ? 2th / (1 - th) : big(Inf)) + d.eigvec_radius[j]
        pt = abs(y) < 1 ? 1 / sqrt(1 - y^2) : big(Inf)
        rad = e * pt + gamma(2 * size(d.V, 1) + 10, p) * sum(abs, view(d.V, :, j))
        Enclosure(v, inflate(rad, p))
    end
end

end # module
