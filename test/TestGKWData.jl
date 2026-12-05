# Checks of the data interface against the files in data/ (no download).
@testset "GKWData (repository data)" begin
    d = load_spectral_data(:repo; precision = 512)
    @test length(d.lambda) == 50
    @test size(d.V) == (513, 50)

    setprecision(BigFloat, 512) do
        # Σ_j ℓ_j(1) v_j = 1 up to the tail ‖Q_50 1‖ ≈ 6e-21.
        for x in (1 // 3, 1 // 2, 1)
            s = sum(d.ell[j] * eigenfunction(d, j, x) for j in 1:50)
            @test abs(s - 1) < 1e-18
        end
        # x = 0 is on the boundary of D_1, where the tail is less well controlled.
        @test abs(sum(d.ell[j] * eigenfunction(d, j, 0) for j in 1:50) - 1) < 1e-12
        # F_0(x) = x and F_1(x) = ψ(1+x) + γ; F_1(1/2) = 2 - 2 ln 2.
        @test abs(distribution_function(d, 0, 1 // 3) - big(1) / 3) < 1e-18
        @test abs(distribution_function(d, 1, 1 // 2) - (2 - 2 * log(big(2)))) < 1e-18
        @test distribution_function(d, 3, 1) ≈ 1 atol = 1e-30
        # Power series of F_1 at x = 1: 1, π²/6 - 1, -(ζ(3) - 1), ...
        c = power_series(d, 1; tol = big(10)^-25)
        @test abs(c[1] - 1) < 1e-18
        @test abs(c[2] - (big(pi)^2 / 6 - 1)) < 1e-18
        zeta3 = parse(BigFloat, "1.2020569031595942853997381615114499907649862923404988817922715553")
        @test abs(c[3] + (zeta3 - 1)) < 1e-18
        @test 70 < length(c) < 120
        # Digit probabilities sum to 1 and tend to Gauss–Kuzmin.
        @test abs(sum(digit_probability(d, 2, k) for k in 1:40) + deviation(d, 2, 1 // 41) +
                  log2(1 + 1 / big(41)) - 1) < 1e-18
        @test abs(digit_probability(d, 30, 1) - gauss_kuzmin(1)) < 1e-14
        @test abs(digit_probability(d, 1, 1) - gauss_kuzmin(1)) > 1e-3
        # Tail bound from the paper.
        @test tail_bound(d, 1) < 1e-20
        @test tail_bound(d, 5) < 1e-100
    end

    # Parsing of a Dataverse file listing.
    json = """{"data":[{"label":"a.tsv","dataFile":{"id":11,"persistentId":"","filename":"a.tab","originalFileName":"a.tsv"}},
              {"label":"README.md","dataFile":{"id":12,"filename":"README.md"}}]}"""
    ids = GKWExperiments.GKWData.dataverse_file_ids(json)
    @test ids == Dict("a.tsv" => 11, "README.md" => 12)
end
