# Run the explorations of the "Explore online" documentation page locally,
# from the certified data, in BigFloat arithmetic.
#
#   julia --project scripts/explore_local.jl            # data from data/ (offline)
#   julia --project scripts/explore_local.jl dataverse  # download from Dataverse first
#
# Plots are written to explore_local/.
using GKWExperiments
using Plots

d = if get(ARGS, 1, "") == "dataverse"
    load_spectral_data(download_certified_data())
else
    load_spectral_data(:repo)
end
println(d)
out = mkpath("explore_local")

# F_n(x) at a point, with the tail bound.
for n in (1, 2, 5)
    x = 1 // 3
    println("F_$n(1/3) = ", distribution_function(d, n, x), "   (tail bound ", Float64(tail_bound(d, n)), ")")
end

# Deviation from the Gauss measure.
xs = range(0, 1; length = 201)
p = plot(; xlabel = "x", ylabel = "F_n(x) - log2(1+x)", legend = :bottomright)
for n in 0:3
    plot!(p, xs, [Float64(deviation(d, n, x).mid) for x in xs]; label = "n = $n")
end
savefig(p, joinpath(out, "deviation.pdf"))

# Continued fraction digits: P(a_{n+1} = k) against Gauss–Kuzmin.
ks = 1:12
println("\nk   P(a_2 = k)                     Gauss–Kuzmin")
for k in ks
    pk = digit_probability(d, 1, k)
    println(rpad(k, 4), rpad(string(Float64(pk.mid), " ± ", Float64(pk.rad)), 40), Float64(gauss_kuzmin(k)))
end

# F_1 as a power series in (x - 1).
ps = power_series(d, 1; tol = big(10)^-30)
c = ps.coefficients
println("\nF_1(x) = Σ c_k (x-1)^k, degree $(length(c) - 1), dropped terms ≤ $(Float64(ps.truncation)); first coefficients:")
foreach(k -> println("  c_$k = ", c[k+1]), 0:5)

# Eigenvalues and eigenfunctions.
p = scatter(1:length(d.lambda), Float64.(abs.(d.lambda)); yscale = :log10, xlabel = "j",
            ylabel = "|λ_j|", label = "", markercolor = [λ > 0 ? :blue : :orange for λ in d.lambda])
savefig(p, joinpath(out, "eigenvalues.pdf"))
p = plot(; xlabel = "x", ylabel = "v_j(x)")
for j in 1:6
    plot!(p, xs, [Float64(eigenfunction(d, j, x).mid) for x in xs]; label = "v_$j")
end
savefig(p, joinpath(out, "eigenfunctions.pdf"))
println("\nPlots written to $out/")
