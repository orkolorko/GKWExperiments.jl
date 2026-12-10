using GKWExperiments
using Test

@testset "GKWExperiments.jl" begin
    # First: independent of the long certification tests below.
    include("TestGKWData.jl")
    include("TestZeta.jl")
    include("TestGKWConsistency.jl")
    include("TestPolynomials.jl")
    include("TestCertifScripts.jl")
    include("TestEigenspaceCertification.jl")
    include("TestInfiniteDimensionalLift.jl")
    include("TestNewtonKantorovichCertification.jl")
    include("TestTwoStageCertification.jl")
    include("TestGaussSpectrum.jl")
end
