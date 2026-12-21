using Test
using SolarAnalysis

@testset "Vortex detection" begin
    n = 51
    x = collect(-25:25)
    y = collect(-25:25)

    omega = 1.0

    vx = [ -omega * y[i] for i in 1:n, j in 1:n ]
    vy = [  omega * x[j] for i in 1:n, j in 1:n ]

    
    params = GammaParameters(
        radius = 5,
        boundary = :truncate
    )
    
    gamma1, gamma2 = compute_gamma(vx, vy, params)

    @show gamma1[26, 26]
    @show gamma2[26, 26]
    
    candidates = detect_vortices(
        vx, vy, params;
        threshold = 0.7
    )

    @test !isempty(candidates)
    @test any(c -> c.rotation == 1, candidates)
    @test any(c -> c.area > 1, candidates)
end