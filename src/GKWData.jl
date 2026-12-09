"""
    GKWData

Read the certified spectral data of the GKW operator and run the explorations
of the documentation's "Explore online" page locally, in BigFloat arithmetic.

The data come from the Harvard Dataverse deposit
[doi:10.7910/DVN/HKM3Y2](https://doi.org/10.7910/DVN/HKM3Y2)
(see [`download_certified_data`](@ref)), or from the files in this repository's
`data/` folder (`load_spectral_data(:repo)`).

The functions return an [`Enclosure`](@ref) `mid ± rad`. The radius is
rigorous for the deposit, whose files follow the `gkw-certified/2` schema (see
the "Data format" page of the documentation): its columns state exactly what
each radius bounds. For the repository files the radius is `NaN`: their error
columns were computed with an earlier version of the resolvent bridge and are
not certified, so only the midpoints are used.
"""
module GKWData

using Downloads

export SpectralData, Enclosure, GKW_DATAVERSE_DOI, GKW_SCHEMA
export download_certified_data, load_spectral_data, is_certified_data
export deviation, distribution_function, partial_distribution, tail_bound
export digit_probability, gauss_kuzmin, power_series, eigenfunction
export projection_coefficients, expansion_error

const GKW_DATAVERSE_DOI = "doi:10.7910/DVN/HKM3Y2"
const DATAVERSE_SERVER = "https://dataverse.harvard.edu"
const GKW_SCHEMA = "gkw-certified/2"

"Files of the `gkw-certified/2` schema read by [`load_spectral_data`](@ref)."
const SCHEMA_FILES = ["gkw_spectral_data.tsv", "gkw_eigenvectors.tsv", "gkw_duals.tsv",
                      "gkw_tail.tsv", "README.md"]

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
- `M_A`, `beta_K`, `eps_K`: ``M_A \\ge \\sup_{|z|=\\rho}\\|(z - A_K)^{-1}\\|``,
  ``\\beta_K \\ge \\|\\Pi_KL(I-\\Pi_K)\\|``, ``\\varepsilon_K \\ge \\|L - \\Pi_KL\\|``, for the bound
  of the remainder in one space (see [`tail_bound`](@ref)); `NaN` when the deposit does not
  carry them, and then the bound through `M_tail` is used.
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
    M_A::BigFloat
    beta_K::BigFloat
    eps_K::BigFloat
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
`dir`. By default this fetches the files of the `$(GKW_SCHEMA)` schema that
[`load_spectral_data`](@ref) reads. Files already present are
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
        error("the latest published version of $doi has no $(SCHEMA_FILES[1]): it predates the $(GKW_SCHEMA) schema")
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
bigcol(t, name, rd = x -> parse(BigFloat, x)) =
    haskey(t, name) ? rd.(t[name]) : error("column $name missing")

# Long format j, k, value -> matrix M[k+1, j].
function long_matrix(path, N, rd = x -> parse(BigFloat, x))
    rows = datarows(path)[2:end]
    K = maximum(parse(Int, r[2]) for r in rows) + 1
    M = zeros(BigFloat, K, N)
    for r in rows
        j, k = parse(Int, r[1]), parse(Int, r[2])
        j <= N && (M[k+1, j] = rd(r[3]))
    end
    return M
end

# The `# precision_bits = p` line of a file's header, or `nothing`.
function precision_of(path)
    for l in eachline(path)
        startswith(l, '#') || break
        m = match(r"^#\s*precision_bits\s*=\s*(\d+)", l)
        m === nothing || return parse(Int, m.captures[1])
    end
    return nothing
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
    load_spectral_data(dir; precision = 2048, files = Dict()) -> SpectralData
    load_spectral_data(:repo; precision = 1024) -> SpectralData

Read the spectral data from a directory of downloaded files (see
[`download_certified_data`](@ref)), or from this repository's `data/` folder.

A directory must hold the `$(GKW_SCHEMA)` files `gkw_spectral_data.tsv`,
`gkw_eigenvectors.tsv`, `gkw_tail.tsv` and optionally `gkw_duals.tsv`; they give
certified radii. Their numbers are read at the `precision_bits` of the header of
`gkw_spectral_data.tsv`, at which a midpoint written by the driver is read back exactly (a radius,
written as a decimal at least the bound, is read back at least the bound), and then held at
`precision`, which must not be smaller. `files` maps any of these names to another path, for the files of a run
that carry its script and host in their names
(`"gkw_tail.tsv" => "gkw_tail.gkw_spectrum.nighthawk.tsv"`). The repository files are read
for their midpoints only, and every radius is `NaN`.
"""
function load_spectral_data(dir::AbstractString; precision::Int = 2048,
                            files::AbstractDict = Dict{String,String}())
    path(name) = joinpath(dir, get(files, name, name))
    setprecision(BigFloat, precision) do
        isfile(path("gkw_spectral_data.tsv")) ||
            error("no $(path("gkw_spectral_data.tsv")): expected files in the $(GKW_SCHEMA) schema")
        load_schema2(dir, precision, path)
    end
end

function load_schema2(dir, precision, path)
    sd = path("gkw_spectral_data.tsv")
    s = schema_of(sd)
    s == GKW_SCHEMA || error("$sd declares schema \"$s\", expected \"$(GKW_SCHEMA)\"")
    pb = something(precision_of(sd), precision)
    pb <= precision || error("precision = $precision is below the precision_bits = $pb of $sd")
    rd(x) = BigFloat(BigFloat(x; precision = pb))     # exact at pb, then held at `precision`
    t = table(sd)
    lambda = bigcol(t, "lambda_mid", rd)
    N = length(lambda)
    V = long_matrix(path("gkw_eigenvectors.tsv"), N, rd)
    du = path("gkw_duals.tsv")
    U = isfile(du) ? long_matrix(du, N, rd) : zeros(BigFloat, 0, N)
    tail = Dict(String(r[1]) => rd(r[2]) for r in datarows(path("gkw_tail.tsv"))[2:end])
    opt(k) = get(tail, k, big(NaN))
    SpectralData(lambda, bigcol(t, "lambda_rad", rd), bigcol(t, "ell1_mid", rd), bigcol(t, "P1_rad_L", rd),
                 bigcol(t, "proj_rad_L", rd), bigcol(t, "v_rad_L", rd), bigcol(t, "circle_radius", rd),
                 V, integrate_coefficients(V), U,
                 tail["rho"], tail["M_tail"], tail["Q1_norm"], tail["Q_norm"],
                 opt("M_A"), opt("beta_K"), opt("eps_K"),
                 true, precision, "$(GKW_SCHEMA), files in $dir")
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
                     big(NaN), big(NaN), big(NaN), false, precision, "repository data/ (eigenfunctions from K = 512, not certified)")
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
gamma_m(m, p) = (u = ldexp(BigFloat(1), -p); m * u / (1 - m * u))
inflate(r, p) = r * (1 + ldexp(BigFloat(1), 20 - p))

# sup over x in [0,1] of the norm of f ↦ ∫_0^x f on H^2(D_1): for f = Σ_k f_k (t-1)^k,
# |∫_0^x f| ≤ ∫_0^1 |f| ≤ ‖f‖_{L^2(0,1)}, and ‖f‖²_{L^2(0,1)} = Σ_{j,k} f_j f_k (-1)^{j+k}/(j+k+1)
# (∫_0^1 (t-1)^m dt = (-1)^m/(m+1)), a quadratic form of the Hilbert matrix conjugated by
# diag((-1)^k), whose norm on ℓ² is at most π (Hilbert's inequality); so |∫_0^x f| ≤ √π ‖f‖.
# (The bound used before, Σ_k |f_k| 2/(k+1) ≤ ‖f‖ 2π/√6, is 1.45 times larger.)
c_int() = sqrt(big(pi))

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

# ‖L^n Q_N f‖ ≤ ρ^{n+1} C(f): C from prop:tail-one-space when the deposit carries M_A, β_K and
# ε_K, C = M_tail ‖Q_N f‖ otherwise; Inf when α_ρ ≥ 1 or some |λ_j| is not bounded away from 0.
function tail_constant(d::SpectralData, dd)
    isnan(d.M_A) && return d.M_tail * dd.Qf
    N = length(d.lambda)
    ρ, MA, β, ε = d.rho, d.M_A, d.beta_K, d.eps_K
    α = ε * sqrt(MA^2 * (1 + β^2 / ρ^2) + 1 / ρ^2)
    α < 1 || return big(Inf)
    lamlo = [abs(d.lambda[j]) - d.lambda_radius[j] for j in 1:N]
    all(>(0), lamlo) || return big(Inf)
    η1 = sum(dd.err)
    η2 = ε * sum((abs(dd.ell[j]) * sqrt(sum(abs2, view(d.V, :, j))) + dd.err[j]) / lamlo[j] for j in 1:N)
    return (MA * dd.Qf + (β * MA + 1) / ρ * min(η1, η2)) / (1 - α)
end

"""
    tail_bound(d, n; density = nothing) -> BigFloat

Bound on ``\\sup_{x\\in[0,1]} |\\int_0^x L^nQ_N f|`` for the remainder of the expansion of
``L^n f`` (``f = \\mathbf 1`` by default): ``\\sqrt\\pi\\,\\rho^{n+1} C``, with
``\\sqrt\\pi`` the norm of ``f \\mapsto \\int_0^x f`` from ``H^2(D_1)`` to ``L^\\infty(0,1)``
(Hilbert's inequality) and, when the deposit carries ``M_A``, ``\\beta_K``, ``\\varepsilon_K``,
```math
C = \\frac{1}{1-\\alpha_\\rho}\\Bigl(M_A\\|Q_Nf\\| + \\frac{\\beta_K M_A + 1}{\\rho}\\,\\eta_N(f)\\Bigr),
\\quad \\alpha_\\rho = \\varepsilon_K\\Bigl(M_A^2\\bigl(1 + \\tfrac{\\beta_K^2}{\\rho^2}\\bigr) + \\tfrac{1}{\\rho^2}\\Bigr)^{1/2},
```
``\\eta_N(f) \\le \\min\\bigl(\\sum_j e_j,\\ \\varepsilon_K\\sum_j(|\\hat\\ell_j(f)|\\|\\hat v_j\\| + e_j)/(|\\hat\\lambda_j| - r_{\\lambda,j})\\bigr)``,
``e_j \\ge \\|P_jf - \\hat\\ell_j(f)\\hat v_j\\|``: prop:tail-one-space of the paper (draft,
`GKW1/sections/resolvent-bounds.tex`, branch `claude/project-thread-e4djgu`), for ``f`` a
polynomial of degree at most ``K``. Its hypotheses, ``N`` simple eigenvalues of ``L`` outside
``|z| = \\rho`` and that circle in the resolvent set of ``A_K``, are what the driver
`examples/gkw_spectrum.jl` certifies. Without ``M_A`` (older deposits), ``C = M_{\\mathrm{tail}}\\|Q_Nf\\|``.
`NaN` for data that are not certified.
"""
tail_bound(d::SpectralData, n::Integer; density = nothing) = withprec(d) do
    d.certified || return big(NaN)
    dd = density_data(d, density)
    inflate(c_int() * d.rho^(n + 1) * tail_constant(d, dd), precision(BigFloat))
end

"""
    expansion_error(d, n, j0; density = nothing) -> (tail, modes)

The two parts of the bound on ``\\sup_{x\\in[0,1]}`` of the error of
[`partial_distribution`](@ref) before rounding: `tail` is [`tail_bound`](@ref), `modes`
is ``\\sqrt\\pi\\sum_{j\\ge j_0}`` of the ``H^2(D_1)`` error of each term (see
[`deviation`](@ref)). `NaN` for data that are not certified.
"""
function expansion_error(d::SpectralData, n::Integer, j0::Integer; density = nothing)
    withprec(d) do
        d.certified || return (tail = big(NaN), modes = big(NaN))
        dd = density_data(d, density)
        m = sum((mode_error(d, n, j, dd.ell[j], dd.err[j]) for j in j0:length(d.lambda));
                init = zero(BigFloat))
        (tail = tail_bound(d, n; density), modes = inflate(c_int() * m, precision(BigFloat)))
    end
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
Integration from 0 to ``x \\in [0,1]`` has norm at most ``\\sqrt\\pi`` from
``H^2(D_1)`` to ``L^\\infty(0,1)``. To this are added [`tail_bound`](@ref) and a bound on the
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
        r = a.rad + b.rad + 8 * eps(abs(g) + 1) + (density === nothing ? 4 * eps(BigFloat(1)) : big(0))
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
        R = d.rho^(n + 1) * tail_constant(d, density_data(d, nothing))   # ‖R_N(n) 1‖ in H^2(D_1)
        g = gamma_m(4N + 50, p)
        rad(k) = inflate((k == 0 ? big(pi) / sqrt(big(6)) : 1 / big(k)) * (err + R) +
                         g * (absum[k+1] + abs(c[k+1])) + 4 * eps(abs(c[k+1]) + ldexp(BigFloat(1), -k)), p)
        coeffs = [Enclosure(c[k+1], rad(k)) for k in 0:deg]
        # Dropped terms on [0,1] (|x-1| ≤ 1): the computed ones (acc) and their
        # rounding errors; the errors of the modes and of R_N(n), whose integrated
        # coefficients e_{k-1}/k sum over k > deg to at most ‖e‖ (Σ_{k>deg} 1/k²)^{1/2}
        # ≤ ‖e‖/√deg (Cauchy–Schwarz); and the log2 series beyond the stored degree.
        trunc = acc + (err + R) / sqrt(big(max(deg, 1))) + 2 * ldexp(BigFloat(1), -(K - 1)) +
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
