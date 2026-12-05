"""
    GKWData

Read the certified spectral data of the GKW operator and run the explorations
of the documentation's "Explore online" page locally, in BigFloat arithmetic.

The data come from the Harvard Dataverse deposit
[doi:10.7910/DVN/HKM3Y2](https://doi.org/10.7910/DVN/HKM3Y2)
(see [`download_certified_data`](@ref)), or from the files in this repository's
`data/` folder (`load_spectral_data(:repo)`).

The functions return an [`Enclosure`](@ref) `mid ± rad`. The radius is
rigorous only for data in the `gkw-certified/2` schema (see the "Data format"
page of the documentation), whose columns state exactly what each radius
bounds. For the data deposited before that schema, and for the repository
files, the radius is `NaN`: their error columns were computed with an earlier
version of the resolvent bridge and are not certified, so only the midpoints
are used.
"""
module GKWData

using Downloads

export SpectralData, Enclosure, GKW_DATAVERSE_DOI, GKW_SCHEMA
export download_certified_data, load_spectral_data, is_certified_data
export deviation, distribution_function, partial_distribution, tail_bound
export digit_probability, gauss_kuzmin, power_series, eigenfunction
export projection_coefficients

const GKW_DATAVERSE_DOI = "doi:10.7910/DVN/HKM3Y2"
const DATAVERSE_SERVER = "https://dataverse.harvard.edu"
const GKW_SCHEMA = "gkw-certified/2"

"Files of the `gkw-certified/2` schema read by [`load_spectral_data`](@ref)."
const SCHEMA_FILES = ["gkw_spectral_data.tsv", "gkw_eigenvectors.tsv", "gkw_duals.tsv",
                      "gkw_tail.tsv", "README.md"]
"Files of the first deposit (uncertified error columns)."
const LEGACY_FILES = ["gkw_spectral_coefficients_K1024.tsv", "gkw_eigenvectors_K1024.tsv",
                      "gkw_resolvent_certification.tsv", "README.md"]

const REPO_DATA = normpath(joinpath(@__DIR__, "..", "data"))

"""
    SpectralData

Spectral data of the GKW operator `L` on ``H^2(D_1)``, as read by
[`load_spectral_data`](@ref).

- `lambda`, `lambda_radius`: ``|\\lambda_j - \\hat\\lambda_j| \\le r_{\\lambda,j}``.
- `ell`: ``\\hat\\ell_j(\\mathbf 1)``, paired with the unit vectors `V[:, j]`.
- `P1_radius`: bound on ``\\|P_j \\mathbf 1 - \\hat\\ell_j(\\mathbf 1)\\, \\hat v_j\\|_{H^2(D_1)}``.
- `proj_radius`: bound on ``\\|P_j - \\hat v_j \\otimes \\hat u_j\\|_{H^2(D_1) \\to H^2(D_1)}``,
  with ``\\hat u_j`` the dual vector `U[:, j]`.
- `v_radius`: bound on ``\\|v_j - \\hat v_j\\|_{H^2(D_1)}`` for the eigenvector
  ``v_j`` of `L` normalised by ``\\langle v_j, \\hat v_j \\rangle = 1``.
- `circle_radius`: radius of the excluding circle ``\\Gamma_j``.
- `V[k+1, j]`: coefficient of ``(x-1)^k`` in ``\\hat v_j``; `W` the same for
  ``\\int_0^x \\hat v_j``; `U[k+1, j]` is ``\\hat u_j((x-1)^k)`` (no rows if
  there are no duals).
- `rho`, `M_tail`, `Q1_norm`, `Q_norm`: the remainder satisfies
  ``\\|R_N(n) f\\| \\le \\rho^{n+1} M_{\\mathrm{tail}} \\|Q_N f\\|``, with
  ``\\|Q_N \\mathbf 1\\| \\le Q_1`` and ``\\|Q_N\\| \\le Q``.
- `certified`: whether the radii are rigorous (schema `gkw-certified/2`).
"""
struct SpectralData
    lambda::Vector{BigFloat}
    lambda_radius::Vector{BigFloat}
    ell::Vector{BigFloat}
    P1_radius::Vector{BigFloat}
    proj_radius::Vector{BigFloat}
    v_radius::Vector{BigFloat}
    circle_radius::Vector{BigFloat}
    V::Matrix{BigFloat}
    W::Matrix{BigFloat}
    U::Matrix{BigFloat}
    rho::BigFloat
    M_tail::BigFloat
    Q1_norm::BigFloat
    Q_norm::BigFloat
    certified::Bool
    precision::Int
    source::String
end

Base.show(io::IO, d::SpectralData) =
    print(io, "SpectralData(N = ", length(d.lambda), " eigenvalues, ", size(d.V, 1),
          " coefficients per eigenfunction, ", d.precision, " bits, ",
          d.certified ? "certified" : "NOT certified (midpoints only)", "; ", d.source, ")")

"""
    is_certified_data(d) -> Bool

Whether the radii of `d` are rigorous (data in the `gkw-certified/2` schema).
"""
is_certified_data(d::SpectralData) = d.certified

# ---------------------------------------------------------------------------
# Downloading from Dataverse
# ---------------------------------------------------------------------------

"""
    download_certified_data(dir = joinpath(homedir(), ".gkw-data"); files = nothing,
                            all = false, force = false) -> dir

Download the data from the Harvard Dataverse deposit $(GKW_DATAVERSE_DOI) into
`dir`. By default this fetches the files of the `$(GKW_SCHEMA)` schema if the
latest published version has them, and the files of the first deposit
otherwise (with a warning: those are not certified). Files already present are
skipped unless `force = true`. With `all = true`, every file of the deposit is
downloaded, including the Galerkin matrix and the Schur factors (several
hundred MB).

Files are requested in their original format (Dataverse may otherwise serve an
ingested `.tab` version of a `.tsv` file).
"""
function download_certified_data(dir::AbstractString = joinpath(homedir(), ".gkw-data");
                                 files = nothing, all::Bool = false, force::Bool = false,
                                 server::AbstractString = DATAVERSE_SERVER,
                                 doi::AbstractString = GKW_DATAVERSE_DOI)
    mkpath(dir)
    listing = String(take!(Downloads.download(
        "$server/api/datasets/:persistentId/versions/:latest-published/files?persistentId=$doi",
        IOBuffer())))
    available = dataverse_file_ids(listing)
    isempty(available) && error("could not read the file list of $doi from $server")
    wanted = if all
        collect(keys(available))
    elseif files !== nothing
        collect(files)
    elseif haskey(available, SCHEMA_FILES[1])
        SCHEMA_FILES
    else
        @warn "The latest version of $doi predates the $(GKW_SCHEMA) schema; its error columns are not certified."
        LEGACY_FILES
    end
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

function schema_of(path)
    for l in eachline(path)
        startswith(l, '#') || break
        m = match(r"^#\s*schema:\s*(\S+)", l)
        m === nothing || return m.captures[1]
    end
    return ""
end

# Columns of a table, by header name.
function table(path)
    rows = datarows(path)
    h = String.(rows[1])
    return Dict(h[i] => [r[i] for r in rows[2:end]] for i in eachindex(h))
end
bigcol(t, name) = haskey(t, name) ? parse.(BigFloat, t[name]) : error("column $name missing")

# Long format j, k, value -> matrix M[k+1, j].
function long_matrix(path, N)
    rows = datarows(path)[2:end]
    K = maximum(parse(Int, r[2]) for r in rows) + 1
    M = zeros(BigFloat, K, N)
    for r in rows
        j, k = parse(Int, r[1]), parse(Int, r[2])
        j <= N && (M[k+1, j] = parse(BigFloat, r[3]))
    end
    return M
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

nans(N) = fill(big(NaN), N)

function legacy_tail()
    t = Dict(r[1] => r[2] for r in datarows(joinpath(REPO_DATA, "tail_bound_N50.txt")))
    return parse(BigFloat, t["rho_tail"]), parse(BigFloat, t["M_inf"]), parse(BigFloat, t["norm_Q_N_1"])
end

"""
    load_spectral_data(dir; precision = 2048) -> SpectralData
    load_spectral_data(:repo; precision = 1024) -> SpectralData

Read the spectral data from a directory of downloaded files (see
[`download_certified_data`](@ref)), or from this repository's `data/` folder.

Files in the `$(GKW_SCHEMA)` schema (`gkw_spectral_data.tsv`,
`gkw_eigenvectors.tsv`, `gkw_tail.tsv` and optionally `gkw_duals.tsv`) give
certified radii. Files of the first deposit (`gkw_spectral_coefficients_K1024.tsv`,
`gkw_eigenvectors_K1024.tsv`) and the repository files are read for their
midpoints only, and every radius is `NaN`.
"""
function load_spectral_data(dir::AbstractString; precision::Int = 2048)
    setprecision(BigFloat, precision) do
        sd = joinpath(dir, "gkw_spectral_data.tsv")
        isfile(sd) ? load_schema2(dir, precision) : load_legacy(dir, precision)
    end
end

function load_schema2(dir, precision)
    sd = joinpath(dir, "gkw_spectral_data.tsv")
    s = schema_of(sd)
    s == GKW_SCHEMA || error("$sd declares schema \"$s\", expected \"$(GKW_SCHEMA)\"")
    t = table(sd)
    lambda = bigcol(t, "lambda_mid")
    N = length(lambda)
    V = long_matrix(joinpath(dir, "gkw_eigenvectors.tsv"), N)
    du = joinpath(dir, "gkw_duals.tsv")
    U = isfile(du) ? long_matrix(du, N) : zeros(BigFloat, 0, N)
    tail = Dict(String(r[1]) => parse(BigFloat, r[2]) for r in datarows(joinpath(dir, "gkw_tail.tsv"))[2:end])
    SpectralData(lambda, bigcol(t, "lambda_rad"), bigcol(t, "ell1_mid"), bigcol(t, "P1_rad_L"),
                 bigcol(t, "proj_rad_L"), bigcol(t, "v_rad_L"), bigcol(t, "circle_radius"),
                 V, integrate_coefficients(V), U,
                 tail["rho"], tail["M_tail"], tail["Q1_norm"], tail["Q_norm"],
                 true, precision, "Dataverse $(GKW_DATAVERSE_DOI) ($(GKW_SCHEMA)), files in $dir")
end

function load_legacy(dir, precision)
    @warn "Reading data that predate the $(GKW_SCHEMA) schema: their error columns are not certified, so all radii are NaN."
    t = table(joinpath(dir, "gkw_spectral_coefficients_K1024.tsv"))
    lambda = bigcol(t, "lambda_j")
    N = length(lambda)
    V = long_matrix(joinpath(dir, "gkw_eigenvectors_K1024.tsv"), N)
    rho, M, Q1 = legacy_tail()
    SpectralData(lambda, nans(N), bigcol(t, "ell_j_1"), nans(N), nans(N), nans(N), nans(N),
                 V, integrate_coefficients(V), zeros(BigFloat, 0, N), rho, M, Q1, big(NaN),
                 false, precision, "first Dataverse deposit, files in $dir (not certified)")
end

function load_spectral_data(src::Symbol; precision::Int = 1024)
    src === :repo || throw(ArgumentError("use a directory or :repo"))
    setprecision(BigFloat, precision) do
        # Columns: j, lambda_j, ell_j(1), ell_radius, sign_certified, eval_encl
        rows = datarows(joinpath(REPO_DATA, "spectral_coefficients_K1024_P2048.txt"))
        lambda = [parse(BigFloat, r[2]) for r in rows]
        ell    = [parse(BigFloat, r[3]) for r in rows]
        N = length(lambda)
        vrows = datarows(joinpath(REPO_DATA, "eigenvectors_K512_P1024.txt"))[2:end]
        V = [parse(BigFloat, vrows[k][j+1]) for k in eachindex(vrows), j in 1:N]
        rho, M, Q1 = legacy_tail()
        SpectralData(lambda, nans(N), ell, nans(N), nans(N), nans(N), nans(N),
                     V, integrate_coefficients(V), zeros(BigFloat, 0, N), rho, M, Q1, big(NaN),
                     false, precision, "repository data/ (eigenfunctions from K = 512, not certified)")
    end
end

# ---------------------------------------------------------------------------
# Enclosures and the error budget
# ---------------------------------------------------------------------------

"""
    Enclosure(mid, rad)

The value `mid ± rad`. `rad` is `NaN` when the data are not certified, and
`Inf` when the quantity cannot be bounded (``v_j`` at ``x = 0``, on the
boundary of ``D_1``).
"""
struct Enclosure
    mid::BigFloat
    rad::BigFloat
end
Base.show(io::IO, e::Enclosure) =
    print(io, e.mid, " ± ", isnan(e.rad) ? "NaN (not certified)" : string(Float64(e.rad, RoundUp)))
Base.in(x::Real, e::Enclosure) = abs(x - e.mid) <= e.rad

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
gamma_m(m, p) = (u = big(2)^-p; m * u / (1 - m * u))
inflate(r, p) = r * (1 + big(2)^(20 - p))

# sup over x in [0,1] of the norm of f ↦ ∫_0^x f on H^2(D_1): with
# w_k(x) = ((x-1)^{k+1} - (-1)^{k+1})/(k+1), |w_k| ≤ 2/(k+1), so
# |∫_0^x f| ≤ ‖f‖ (Σ_k 4/(k+1)^2)^{1/2} = ‖f‖ · 2π/√6.
c_int() = 2 * big(pi) / sqrt(big(6))

# An initial density, given by its coefficients in (x-1)^k (exact), and what
# the expansion needs from it: ℓ̂_j(f), the H^2(D_1) error e_j of
# ℓ̂_j(f) v̂_j against P_j f, the mass ∫_0^1 f (P_1 f = (∫f)/((1+x) ln 2)),
# and a bound on ‖Q_N f‖.
struct Density
    ell::Vector{BigFloat}
    err::Vector{BigFloat}
    mass::BigFloat
    Qf::BigFloat
end

function density_data(d::SpectralData, f)
    N = length(d.lambda)
    f === nothing && return Density(d.ell, d.P1_radius, big(1), d.Q1_norm)
    size(d.U, 1) > 0 ||
        error("these data have no dual functionals (gkw_duals.tsv): only the uniform density is available")
    fk = BigFloat.(f)
    length(fk) <= size(d.U, 1) ||
        error("the density has more coefficients than the dual vectors ($(size(d.U, 1)))")
    K = length(fk)
    p = precision(BigFloat)
    nf = inflate(sqrt(sum(abs2, fk)), p)                          # ‖f‖ in H^2(D_1)
    ell = [sum(d.U[k, j] * fk[k] for k in 1:K) for j in 1:N]
    g = gamma_m(K + 5, p)
    err = [d.proj_radius[j] * nf + g * sum(abs(d.U[k, j] * fk[k]) for k in 1:K) for j in 1:N]
    # ∫_0^1 (t-1)^k dt = (-1)^k/(k+1)
    mass = sum(fk[k+1] * (iseven(k) ? 1 : -1) / (k + 1) for k in 0:K-1)
    return Density(ell, err, mass, d.Q_norm * nf)
end

# H^2(D_1) error of the j-th term λ_j^n P_j f against λ̂^n ℓ̂_j(f) v̂_j:
# |λ^n a - λ̂^n â| ≤ δ (|â| + e) + |λ̂|^n e, with δ = (|λ̂| + r_λ)^n - |λ̂|^n.
function mode_error(d::SpectralData, n, j, a, e)
    l = abs(d.lambda[j])
    dl = (l + d.lambda_radius[j])^n - l^n
    return dl * (abs(a) + e) + l^n * e
end

"""
    tail_bound(d, n; density = nothing) -> BigFloat

Bound on ``\\sup_{x\\in[0,1]} |\\int_0^x R_N(n) f|`` for the remainder of the
expansion of ``L^n f`` (``f = \\mathbf 1`` by default):
``\\frac{2\\pi}{\\sqrt 6}\\, \\rho^{n+1} M_{\\mathrm{tail}} \\|Q_N f\\|``.
`NaN` for data that are not certified.
"""
tail_bound(d::SpectralData, n::Integer; density = nothing) = withprec(d) do
    d.certified || return big(NaN)
    dd = density_data(d, density)
    inflate(c_int() * d.rho^(n + 1) * d.M_tail * dd.Qf, precision(BigFloat))
end

"""
    projection_coefficients(d, f) -> (ell, P_error)

For a density ``f = \\sum_k f_k (x-1)^k`` given by its coefficients `f` (needs
the dual vectors of `gkw_duals.tsv`): `ell[j]` is
``\\hat\\ell_j(f) = \\sum_k \\hat u_j((x-1)^k) f_k`` and `P_error[j]` bounds
``\\|P_j f - \\hat\\ell_j(f)\\, \\hat v_j\\|_{H^2(D_1)}``, which is `proj_radius`
times ``\\|f\\|`` plus rounding (`NaN` for data that are not certified).
"""
function projection_coefficients(d::SpectralData, f)
    withprec(d) do
        dd = density_data(d, f)
        (ell = dd.ell,
         P_error = d.certified ? inflate.(dd.err, precision(BigFloat)) : fill(big(NaN), length(dd.ell)))
    end
end

"""
    partial_distribution(d, n, x, j0; density = nothing) -> Enclosure

``\\int_0^x \\sum_{j \\ge j_0} \\lambda_j^n P_j f`` (``f = \\mathbf 1`` by default),
with the remainder ``\\int_0^x R_N(n) f`` included in the radius.
"""
function partial_distribution(d::SpectralData, n::Integer, x, j0::Integer; density = nothing)
    withprec(d) do
        p = precision(BigFloat)
        y = big_x(x) - 1
        abs(y) <= 1 || throw(DomainError(x, "x must be in [0, 1]"))
        dd = density_data(d, density)
        N, K = length(d.lambda), size(d.W, 1)
        s = zero(BigFloat); absum = zero(BigFloat); err = zero(BigFloat)
        for j in j0:N
            a = d.lambda[j]^n * dd.ell[j]
            s += a * horner(view(d.W, :, j), y)
            absum += abs(a) * sum(abs, view(d.W, :, j))
            d.certified && (err += mode_error(d, n, j, dd.ell[j], dd.err[j]))
        end
        d.certified || return Enclosure(s, big(NaN))
        rad = c_int() * err + tail_bound(d, n; density) + gamma_m(4K + 4N + 4n + 50, p) * absum
        Enclosure(s, inflate(rad, p))
    end
end

"""
    deviation(d, n, x; density = nothing) -> Enclosure

``F_n(x) - m \\log_2(1+x)`` where ``m = \\int_0^1 f``: the sum over the modes
``j \\ge 2`` (no cancellation) plus the remainder.

**Error budget** (certified data). For each mode, in ``H^2(D_1)``, the data
give ``e_j \\ge \\|P_j f - \\hat\\ell_j(f) \\hat v_j\\|``: the column `P1_rad_L`
for ``f = \\mathbf 1``, and `proj_rad_L` times ``\\|f\\|`` otherwise. With
``\\delta_j = (|\\hat\\lambda_j| + r_{\\lambda,j})^n - |\\hat\\lambda_j|^n``, the
``j``-th term is off by at most ``\\delta_j(|\\hat\\ell_j(f)| + e_j) + |\\hat\\lambda_j|^n e_j``.
Integration from 0 to ``x \\in [0,1]`` has norm at most ``2\\pi/\\sqrt 6`` on
``H^2(D_1)``. To this are added [`tail_bound`](@ref) and a bound on the
rounding errors of the evaluation.
"""
deviation(d::SpectralData, n::Integer, x; density = nothing) =
    partial_distribution(d, n, x, 2; density)

"""
    distribution_function(d, n, x; density = nothing) -> Enclosure

``F_n(x) = \\int_0^x L^n f``: for ``f = \\mathbf 1`` (default) the distribution
function of ``T^n x`` for ``x`` uniform on ``[0,1]`` and ``T`` the Gauss map.
`density` is a vector of coefficients of ``f`` in ``(x-1)^k`` (needs the dual
vectors). The ``j = 1`` term is exact: ``P_1 f = (\\int_0^1 f)/((1+x)\\ln 2)``,
whose integral is ``(\\int_0^1 f) \\log_2(1+x)``. The enclosure is for the point
`BigFloat(x)`.
"""
function distribution_function(d::SpectralData, n::Integer, x; density = nothing)
    withprec(d) do
        dev = deviation(d, n, x; density)
        m = density_data(d, density).mass
        l = m * log2(1 + big_x(x))
        Enclosure(l + dev.mid, inflate(dev.rad + 8 * eps(abs(l) + 1), precision(BigFloat)))
    end
end

"""
    gauss_kuzmin(k) -> BigFloat

The Gauss–Kuzmin law ``\\log_2(1 + 1/(k(k+2)))``.
"""
gauss_kuzmin(k::Integer) = log2(1 + 1 / big(k * (k + 2)))

"""
    digit_probability(d, n, k; density = nothing) -> Enclosure

``\\mathbb P(a_{n+1} = k) = F_n(1/k) - F_n(1/(k+1))``, where
``x = [0; a_1, a_2, \\dots]`` has density ``f`` (uniform by default).
"""
function digit_probability(d::SpectralData, n::Integer, k::Integer; density = nothing)
    withprec(d) do
        a, b = deviation(d, n, 1 // k; density), deviation(d, n, 1 // (k + 1); density)
        m = density_data(d, density).mass
        g = m * gauss_kuzmin(k)
        # The points 1/k and 1/(k+1) are rounded to BigFloat, which moves F_n by
        # at most sup|L^n f| times the rounding. For f = 1: L^n 1 ≤ 2 ln 2 · h ≤ 2,
        # with h = 1/((1+x) ln 2) invariant and 1 ≤ 2 ln 2 · h. For other f we
        # do not bound sup|L^n f|, and report the probability at the rounded points.
        r = a.rad + b.rad + 8 * eps(abs(g) + 1) + (density === nothing ? 4 * eps(big(1)) : big(0))
        Enclosure(g + a.mid - b.mid, inflate(r, precision(BigFloat)))
    end
end

"""
    power_series(d, n; tol = 10^-30) -> (coefficients, truncation)

Coefficients of ``F_n(x) = \\sum_k c_k (x-1)^k`` (``f = \\mathbf 1``) as a vector
of [`Enclosure`](@ref)s for ``k = 0, \\dots, \\mathrm{deg}``, where `deg` is the
smallest degree for which the dropped computed terms add up to at most `tol`
on ``[0,1]``; `truncation` bounds the sum of the moduli of all dropped terms of
the true series on ``[0,1]``.

The ``\\log_2(1+x)`` part uses its exact series
``1 + \\sum_{k\\ge1} (-1)^{k+1} (x-1)^k / (k\\, 2^k \\ln 2)``. The ``k``-th
coefficient of ``\\int_0^x g`` is ``g_{k-1}/k`` (for ``k \\ge 1``), so the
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
            d.certified && (err += mode_error(d, n, j, d.ell[j], d.P1_radius[j]))
        end
        deg, acc = K - 1, zero(BigFloat)
        for k in K-1:-1:1
            acc + abs(c[k+1]) > tol && break
            acc += abs(c[k+1])
            deg = k - 1
        end
        if !d.certified
            return (coefficients = [Enclosure(c[k+1], big(NaN)) for k in 0:deg], truncation = big(NaN))
        end
        R = d.rho^(n + 1) * d.M_tail * d.Q1_norm          # ‖R_N(n) 1‖ in H^2(D_1)
        g = gamma_m(4N + 50, p)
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

``v_j(x)`` for the eigenvector normalised by ``\\langle v_j, \\hat v_j\\rangle = 1``.
Point evaluation at ``x`` costs a factor ``(1 - (x-1)^2)^{-1/2}`` on the
``H^2(D_1)`` error `v_radius`, which is infinite at ``x = 0``, on the boundary
of ``D_1``.
"""
function eigenfunction(d::SpectralData, j::Integer, x)
    withprec(d) do
        p = precision(BigFloat)
        y = big_x(x) - 1
        v = horner(view(d.V, :, j), y)
        d.certified || return Enclosure(v, big(NaN))
        pt = abs(y) < 1 ? 1 / sqrt(1 - y^2) : big(Inf)
        rad = d.v_radius[j] * pt + gamma_m(2 * size(d.V, 1) + 10, p) * sum(abs, view(d.V, :, j))
        Enclosure(v, inflate(rad, p))
    end
end

end # module
