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
        @test isnan(tail_bound(d, 1))   # repository data are not certified
    end
end

@testset "GKWData (gkw-certified/2 schema, enclosures)" begin
    # Write the repository data in the gkw-certified/2 layout, with stand-in
    # radii of 1e-40, and check the loader and that the enclosures contain
    # known exact values. The duals are e_1 only (ℓ_j(1) = u_j(1)), enough to
    # exercise density = [1] against the default f = 1.
    dir = mktempdir()
    setprecision(BigFloat, 1024) do
        src = joinpath(pkgdir(GKWExperiments), "data")
        rows = [split(l, '\t') for l in eachline(joinpath(src, "spectral_coefficients_K1024_P2048.txt"))
                if !startswith(l, '#') && !isempty(strip(l))]
        hdr = ["j", "lambda_mid", "lambda_rad", "circle_center", "circle_radius", "eps_K",
               "resolvent_sup_LK", "alpha", "resolvent_sup_L", "proj_err_L_LK", "proj_rad_L",
               "ell1_mid", "ell1_rad_finite", "P1_rad_L", "v_rad_finite", "v_rad_L", "ell1_sign_certified"]
        open(joinpath(dir, "gkw_spectral_data.tsv"), "w") do io
            println(io, "# schema: gkw-certified/2")
            println(io, "# test fixture")
            println(io, join(hdr, '\t'))
            for r in rows
                println(io, join([r[1], r[2], r[6], r[2], "1e-3", "1e-180", "1.0", "0.5", "2.0",
                                  "1e-40", "1e-40", r[3], "1e-40", "1e-40", "1e-40", "1e-40", "YES"], '\t'))
            end
        end
        vrows = [split(l, '\t') for l in eachline(joinpath(src, "eigenvectors_K512_P1024.txt"))
                 if !startswith(l, '#') && !isempty(strip(l))][2:end]
        open(joinpath(dir, "gkw_eigenvectors.tsv"), "w") do io
            println(io, "# schema: gkw-certified/2")
            println(io, "j\tk\tvalue")
            for j in 1:50, (k, r) in enumerate(vrows)
                println(io, j, '\t', k - 1, '\t', r[j+1])
            end
        end
        open(joinpath(dir, "gkw_duals.tsv"), "w") do io
            println(io, "# schema: gkw-certified/2")
            println(io, "j\tk\tvalue")
            for (j, r) in enumerate(rows)
                println(io, j, "\t0\t", r[3])
            end
        end
        open(joinpath(dir, "gkw_tail.tsv"), "w") do io
            println(io, "# schema: gkw-certified/2")
            println(io, "key\tvalue")
            println(io, "N\t50\nrho\t1.014211211094125e-21\nM_tail\t6.061705280481548e+41")
            println(io, "Q1_norm\t6.138280910626505e-21\nQ_norm\t2.0")
        end
    end

    d = load_spectral_data(dir; precision = 1024)
    @test is_certified_data(d)
    @test length(d.lambda) == 50 && size(d.V) == (513, 50) && size(d.U) == (1, 50)

    setprecision(BigFloat, 1024) do
        F = distribution_function(d, 1, 1 // 2)
        @test (2 - 2 * log(big(2))) in F
        @test 0 < F.rad < 1e-18
        @test big(1) / 3 in distribution_function(d, 0, 1 // 3)   # tail bound is large at n = 0
        F5 = distribution_function(d, 5, 1)
        @test big(1) in F5 && F5.rad < 1e-30
        ps = power_series(d, 1; tol = big(10)^-25)
        @test (big(pi)^2 / 6 - 1) in ps.coefficients[2]
        @test 0 < ps.truncation < 1e-20
        p = digit_probability(d, 1, 1)
        @test 0 < p.rad < 1e-18
        @test isinf(eigenfunction(d, 2, 0).rad)
        @test eigenfunction(d, 2, 1 // 2).rad < 1e-30
        # density = [1] is f = 1 through the duals.
        Fd = distribution_function(d, 1, 1 // 2; density = [1])
        @test abs(Fd.mid - F.mid) < 1e-100
        @test (2 - 2 * log(big(2))) in Fd
        pc = projection_coefficients(d, [1])
        @test pc.ell == d.ell
        println("GKWData: F_1(1/2) = ", F)
    end

    # The remainder in one space (prop:tail-one-space): a gkw_tail with M_A, beta_K and eps_K,
    # under another name through `files`
    for (name, eps) in (("gkw_tail.one.tsv", "1e-300"), ("gkw_tail.big_eps.tsv", "1e-10"))
        open(joinpath(dir, name), "w") do io
            println(io, "# schema: gkw-certified/2")
            println(io, "key\tvalue")
            println(io, "N\t50\nrho\t1.014211211094125e-21\nM_tail\t6.061705280481548e+41")
            println(io, "Q1_norm\t6.138280910626505e-21\nQ_norm\t2.0")
            println(io, "M_A\t1.0e+41\nbeta_K\t0.0603\neps_K\t", eps)
        end
    end
    d1 = load_spectral_data(dir; precision = 1024, files = Dict("gkw_tail.tsv" => "gkw_tail.one.tsv"))
    dI = load_spectral_data(dir; precision = 1024, files = Dict("gkw_tail.tsv" => "gkw_tail.big_eps.tsv"))
    @test isnan(d.M_A) && d1.M_A == big"1.0e41"
    setprecision(BigFloat, 1024) do
        # η_N: item 1 is 50e-40, item 2 is below 1e-270, so the bound is √π ρ^{n+1} M_A ‖Q_N 1‖
        # up to the η term, (β M_A + 1) η / ρ ≈ 1e-200, and the rounding
        ρ, Q1 = d1.rho, d1.Q1_norm
        for n in (1, 3)
            t = tail_bound(d1, n)
            ref = sqrt(big(pi)) * ρ^(n + 1) * d1.M_A * Q1
            @test ref <= t <= ref * (1 + big"1e-100")
            @test t < tail_bound(d, n)              # sharper than M_tail and 2π/√6 here
        end
        @test isinf(tail_bound(dI, 1))              # α_ρ ≥ 1
        e = expansion_error(d1, 2, 2)
        @test e.tail == tail_bound(d1, 2) && 0 < e.modes < 1e-38
        F = distribution_function(d1, 1, 1 // 2)
        @test (2 - 2 * log(big(2))) in F
        @test F.rad < distribution_function(d, 1, 1 // 2).rad
        @test isnan(expansion_error(load_spectral_data(:repo; precision = 512), 1, 1).tail)
    end

    @test_throws ErrorException load_spectral_data(mktempdir())

    # Parsing of a Dataverse file listing.
    json = """{"data":[{"label":"a.tsv","dataFile":{"id":11,"persistentId":"","filename":"a.tab","originalFileName":"a.tsv"}},
              {"label":"README.md","dataFile":{"id":12,"filename":"README.md"}}]}"""
    ids = GKWExperiments.GKWData.dataverse_file_ids(json)
    @test ids == Dict("a.tsv" => 11, "README.md" => 12)
end
