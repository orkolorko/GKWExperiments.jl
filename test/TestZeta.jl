using ArbNumerics

setprecision(256)

@testset "ArbZeta: basic correctness" begin
    # --- real known values ---
    ζ2 = dirichlet_zeta(ArbComplex(2))
    ζ4 = dirichlet_zeta(ArbComplex(4))
    ζ0 = dirichlet_zeta(ArbComplex(0))
    ζm1 = dirichlet_zeta(ArbComplex(-1))

    @test isapprox(Float64(real(ζ2)), π^2 / 6; rtol=1e-15)
    @test isapprox(Float64(real(ζ4)), π^4 / 90; rtol=1e-15)
    @test isapprox(Float64(real(ζ0)), -0.5; atol=1e-15)
    @test isapprox(Float64(real(ζm1)), -1/12; atol=1e-15)

    # --- consistency: ζ(s) = ζ(s,1) ---
    for x in (0.5, 2.0, 3.5)
        s = ArbComplex(x)
        z1 = dirichlet_zeta(s)
        z2 = hurwitz_zeta(s, ArbComplex(1))
        @test abs(Float64(real(z1 - z2))) < 1e-30
        @test abs(Float64(imag(z1 - z2))) < 1e-30
    end

    # --- consistency on complex argument ---
    s_complex = ArbComplex(0.5, 14.134725141734693790)
    z_dir = dirichlet_zeta(s_complex)
    z_hur = hurwitz_zeta(s_complex, ArbComplex(1))
    diff = abs(Float64(real(z_dir - z_hur))) + abs(Float64(imag(z_dir - z_hur)))
    @test diff < 1e-25

    println("\nSample values:")
    println("ζ(2)   ≈ ", ζ2)
    println("ζ(4)   ≈ ", ζ4)
    println("ζ(0)   ≈ ", ζ0)
    println("ζ(-1)  ≈ ", ζm1)
    println("ζ(½+i14.13) ≈ ", z_dir)
end

# ζ(s, 2) = ζ(s) − 1: the difference of the balls of hurwitz_zeta_2 and hurwitz_zeta contains 0,
# at arguments 2 + t of the GKW assembly and at a complex one; and the sequence t = 0..4096 at
# 3160 bits, on which hurwitz_zeta did not return at t = 150, returns.
@testset "hurwitz_zeta_2" begin
    has0(x::ArbReal{P}) where {P} =
        ccall(ArbNumerics.@libarb(arb_contains_zero), Cint, (Ref{ArbReal{P}},), x) != 0
    for P in (256, 1048)
        two = ArbComplex{P}(2)
        for w in (ArbComplex{P}(2), ArbComplex{P}(3), ArbComplex{P}(152), ArbComplex{P}(2.5, 7.0))
            d = hurwitz_zeta_2(w) - hurwitz_zeta(w, two)
            @test has0(real(d)) && has0(imag(d))
            z = real(hurwitz_zeta_2(w))       # relative accuracy, |ζ(w, 2)| ≈ 2^(-Re w)
            @test BigFloat(radius(z)) <= big(2.0)^(-P + 40) * abs(BigFloat(midpoint(z)))
        end
    end
    P = 3160
    t0 = time()
    for t in 0:4096
        z = real(hurwitz_zeta_2(ArbComplex{P}(2 + t)))
        t % 512 == 0 && @test BigFloat(radius(z)) <= big(2.0)^(-P + 40) * abs(BigFloat(midpoint(z)))
    end
    @test time() - t0 < 120
end
