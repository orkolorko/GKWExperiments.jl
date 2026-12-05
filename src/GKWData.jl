"""
    GKWData

Read the certified spectral data of the GKW operator and run the explorations
of the documentation's "Explore online" page locally, in BigFloat arithmetic.

The data come either from the Harvard Dataverse deposit
[doi:10.7910/DVN/HKM3Y2](https://doi.org/10.7910/DVN/HKM3Y2)
(see [`download_certified_data`](@ref)) or from the files in this repository's
`data/` folder (`load_spectral_data(:repo)`).

These functions evaluate the truncated spectral expansion
``L^n \\mathbf 1 \\approx \\sum_{j \\le N} \\lambda_j^n \\ell_j(\\mathbf 1) v_j`` with the
certified midpoints. They do not propagate the enclosure radii themselves:
[`tail_bound`](@ref) returns the paper's bound on the truncation remainder, and
the radii of ``\\lambda_j``, ``\\ell_j(\\mathbf 1)`` and ``v_j`` are stored in the
returned [`SpectralData`](@ref) for anyone who wants a rigorous error budget.
"""
module GKWData

using Downloads

export SpectralData, GKW_DATAVERSE_DOI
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
`circle_radius` (radius of the excluding circle ``\\Gamma_j``, or empty),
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
        circ = col("circle_radius") === nothing ? BigFloat[] : getcol("circle_radius")
        N = length(lambda)

        vrows = datarows(joinpath(dir, "gkw_eigenvectors_K1024.tsv"))[2:end]
        K = maximum(parse(Int, r[2]) for r in vrows) + 1
        V = zeros(BigFloat, K, N)
        for r in vrows
            j, k = parse(Int, r[1]), parse(Int, r[2])
            j <= N && (V[k+1, j] = parse(BigFloat, r[3]))
        end
        rho, pref = read_tail()
        SpectralData(lambda, lamr, ell, ellr, circ, V, integrate_coefficients(V), rho, pref,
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
        SpectralData(lambda, lamr, ell, ellr, BigFloat[], V, integrate_coefficients(V), rho, pref,
                     precision, "repository data/ (eigenfunctions from K = 512)")
    end
end

# ---------------------------------------------------------------------------
# Explorations
# ---------------------------------------------------------------------------

function horner(c::AbstractVector, y)
    s = zero(y)
    for k in length(c):-1:1
        s = s * y + c[k]
    end
    return s
end

withprec(f, d::SpectralData) = setprecision(f, BigFloat, d.precision)
big_x(x) = BigFloat(x)   # Rational inputs such as 1//3 are rounded once, at full precision

"""
    partial_distribution(d, n, x, j0) -> BigFloat

``F_n^{(j_0)}(x) = \\int_0^x \\sum_{j \\ge j_0} \\lambda_j^n \\ell_j(\\mathbf 1) v_j``.
"""
function partial_distribution(d::SpectralData, n::Integer, x, j0::Integer)
    withprec(d) do
        y = big_x(x) - 1
        s = zero(BigFloat)
        for j in j0:length(d.lambda)
            s += d.lambda[j]^n * d.ell[j] * horner(view(d.W, :, j), y)
        end
        s
    end
end

"""
    deviation(d, n, x) -> BigFloat

``F_n(x) - \\log_2(1+x)``, summed over the modes ``j \\ge 2`` (no cancellation).
"""
deviation(d::SpectralData, n::Integer, x) = partial_distribution(d, n, x, 2)

"""
    distribution_function(d, n, x) -> BigFloat

``F_n(x) = \\int_0^x L^n \\mathbf 1``: the distribution function of ``T^n x`` for
``x`` uniform on ``[0,1]`` and ``T`` the Gauss map. The ``j = 1`` term is
``\\log_2(1+x)`` in closed form. The truncation error is at most
[`tail_bound`](@ref)`(d, n)`.
"""
distribution_function(d::SpectralData, n::Integer, x) =
    withprec(d) do
        log2(1 + big_x(x)) + deviation(d, n, x)
    end

"""
    tail_bound(d, n) -> BigFloat

The paper's bound ``\\sqrt{\\pi}\\, C \\rho^{n+1}`` on
``\\sup_{x\\in[0,1]} |F_n(x) - \\int_0^x \\sum_{j\\le N} \\lambda_j^n \\ell_j(\\mathbf 1) v_j|``.
"""
tail_bound(d::SpectralData, n::Integer) = withprec(d) do
    sqrt(big(pi)) * d.prefactor * d.rho^(n + 1)
end

"""
    gauss_kuzmin(k) -> BigFloat

The Gauss–Kuzmin law ``\\log_2(1 + 1/(k(k+2)))``.
"""
gauss_kuzmin(k::Integer) = log2(1 + 1 / big(k * (k + 2)))

"""
    digit_probability(d, n, k) -> BigFloat

``\\mathbb P(a_{n+1} = k) = F_n(1/k) - F_n(1/(k+1))`` for ``x`` uniform,
where ``x = [0; a_1, a_2, \\dots]``.
"""
digit_probability(d::SpectralData, n::Integer, k::Integer) = withprec(d) do
    gauss_kuzmin(k) + deviation(d, n, 1 // k) - deviation(d, n, 1 // (k + 1))
end

"""
    power_series(d, n; tol = 10^-30) -> Vector{BigFloat}

Coefficients `c` of ``F_n(x) \\approx \\sum_k c[k+1] (x-1)^k``, truncated at the
smallest degree for which the dropped terms add up to at most `tol` on
``[0,1]``. The ``\\log_2(1+x)`` part uses its exact series
``1 + \\sum_{k\\ge1} (-1)^{k+1} (x-1)^k / (k\\, 2^k \\ln 2)``.
"""
function power_series(d::SpectralData, n::Integer; tol = big(10)^-30)
    withprec(d) do
        K = size(d.W, 1)
        c = zeros(BigFloat, K)
        c[1] = 1
        l2 = log(big(2))
        for k in 1:K-1
            c[k+1] = (isodd(k) ? 1 : -1) / (k * big(2)^k * l2)
        end
        for j in 2:length(d.lambda)
            a = d.lambda[j]^n * d.ell[j]
            c .+= a .* view(d.W, :, j)
        end
        deg, acc = K - 1, zero(BigFloat)
        for k in K-1:-1:1
            acc + abs(c[k+1]) > tol && break
            acc += abs(c[k+1])
            deg = k - 1
        end
        c[1:deg+1]
    end
end

"""
    eigenfunction(d, j, x) -> BigFloat

``v_j(x)``, normalised as in the data (unit coefficient vector).
"""
eigenfunction(d::SpectralData, j::Integer, x) = withprec(d) do
    horner(view(d.V, :, j), big_x(x) - 1)
end

end # module
