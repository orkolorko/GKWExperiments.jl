# Checks of the data interface against the files in data/ (no download).
@testset "GKWData (repository data, midpoints)" begin
    d = load_spectral_data(:repo; precision = 512)
    @test length(d.lambda) == 50
    @test size(d.V) == (513, 50)

    setprecision(BigFloat, 512) do
        # Σ_j ℓ_j(1) v_j = 1 up to the tail ‖Q_50 1‖ ≈ 6e-21.
        for x in (1 // 3, 1 // 2, 1)
            s = sum(d.ell[j] * eigenfunction(d, j, x).mid for j in 1:50)
            @test abs(s - 1) < 1e-18
        end
        # x = 0 is on the boundary of D_1, where the tail is less well controlled.
        @test abs(sum(d.ell[j] * eigenfunction(d, j, 0).mid for j in 1:50) - 1) < 1e-12
        # F_0(x) = x and F_1(x) = ψ(1+x) + γ; F_1(1/2) = 2 - 2 ln 2.
        @test abs(distribution_function(d, 0, 1 // 3).mid - big(1) / 3) < 1e-18
        @test abs(distribution_function(d, 1, 1 // 2).mid - (2 - 2 * log(big(2)))) < 1e-18
        @test isnan(distribution_function(d, 1, 1 // 2).rad)     # no rigorous radius for :repo
        @test abs(distribution_function(d, 3, 1).mid - 1) < 1e-30
        # Power series of F_1 at x = 1: 1, π²/6 - 1, -(ζ(3) - 1), ...
        c = power_series(d, 1; tol = big(10)^-25).coefficients
        @test abs(c[1].mid - 1) < 1e-18
        @test abs(c[2].mid - (big(pi)^2 / 6 - 1)) < 1e-18
        zeta3 = parse(BigFloat, "1.2020569031595942853997381615114499907649862923404988817922715553")
        @test abs(c[3].mid + (zeta3 - 1)) < 1e-18
        @test 70 < length(c) < 120
        # Digit probabilities sum to 1 and tend to Gauss–Kuzmin.
        @test abs(sum(digit_probability(d, 2, k).mid for k in 1:40) + deviation(d, 2, 1 // 41).mid +
                  log2(1 + 1 / big(41)) - 1) < 1e-18
        @test abs(digit_probability(d, 30, 1).mid - gauss_kuzmin(1)) < 1e-14
        @test abs(digit_probability(d, 1, 1).mid - gauss_kuzmin(1)) > 1e-3
        @test tail_bound(d, 1) < 1e-20
        @test tail_bound(d, 5) < 1e-100
    end
end

@testset "GKWData (Dataverse file format, enclosures)" begin
    # Write the repository data in the Dataverse layout, with stand-in radii
    # for the projector and eigenvector errors, and check the loader and that
    # the enclosures contain known exact values.
    dir = mktempdir()
    setprecision(BigFloat, 1024) do
        src = joinpath(pkgdir(GKWExperiments), "data")
        rows = [split(l, '\t') for l in eachline(joinpath(src, "spectral_coefficients_K1024_P2048.txt"))
                if !startswith(l, '#') && !isempty(strip(l))]
        open(joinpath(dir, "gkw_spectral_coefficients_K1024.tsv"), "w") do io
            println(io, "# test fixture")
            println(io, "j\tlambda_j\tell_j_1\tell_radius\teigvec_radius\teval_encl\tproj_error\tM_inf\tcircle_radius\tsign_certified")
            for r in rows
                println(io, join([r[1], r[2], r[3], r[4], "1e-40", r[6], "1e-40", "1.0", "1e-3", r[5]], '\t'))
            end
        end
        vrows = [split(l, '\t') for l in eachline(joinpath(src, "eigenvectors_K512_P1024.txt"))
                 if !startswith(l, '#') && !isempty(strip(l))][2:end]
        open(joinpath(dir, "gkw_eigenvectors_K1024.tsv"), "w") do io
            println(io, "# test fixture")
            println(io, "j\tk\tcoefficient")
            for j in 1:50, (k, r) in enumerate(vrows)
                println(io, j, '\t', k - 1, '\t', r[j+1])
            end
        end
    end

    d = load_spectral_data(dir; precision = 1024)
    @test length(d.lambda) == 50 && size(d.V) == (513, 50)
    @test length(d.proj_error) == 50 && length(d.circle_radius) == 50

    setprecision(BigFloat, 1024) do
        F = distribution_function(d, 1, 1 // 2)
        @test (2 - 2 * log(big(2))) in F
        @test 0 < F.rad < 1e-18
        F0 = distribution_function(d, 0, 1 // 3)
        @test big(1) / 3 in F0                         # tail bound is large at n = 0
        @test distribution_function(d, 5, 1).rad < 1e-30
        @test big(1) in distribution_function(d, 5, 1)
        c = power_series(d, 1; tol = big(10)^-25)
        @test (big(pi)^2 / 6 - 1) in c.coefficients[2]
        @test 0 < c.truncation < 1e-20
        p = digit_probability(d, 1, 1)
        @test 0 < p.rad < 1e-18
        @test isinf(eigenfunction(d, 2, 0).rad)
        @test eigenfunction(d, 2, 1 // 2).rad < 1e-30
        println("GKWData: F_1(1/2) = ", F)
    end

    # Parsing of a Dataverse file listing.
    json = """{"data":[{"label":"a.tsv","dataFile":{"id":11,"persistentId":"","filename":"a.tab","originalFileName":"a.tsv"}},
              {"label":"README.md","dataFile":{"id":12,"filename":"README.md"}}]}"""
    ids = GKWExperiments.GKWData.dataverse_file_ids(json)
    @test ids == Dict("a.tsv" => 11, "README.md" => 12)
end
