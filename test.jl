# using Test
# using SolarAnalysis


# @testset "Vortex detection" begin

#     # --------------------------------------------------
#     # Synthetic solid-body counter-clockwise rotation
#     # --------------------------------------------------

#     n = 51
#     omega = 1.0
#     dx = 1.0
#     dy = 1.0

#     x = [(j - 26) * dx for i in 1:n, j in 1:n]
#     y = [(i - 26) * dy for i in 1:n, j in 1:n]

#     vx = -omega .* y
#     vy =  omega .* x

#     params = GammaParameters(
#         radius = 5,
#         pixel_scale = 1.0,
#         boundary = :truncate,
#         connectivity = :eight
#     )

#     # --------------------------------------------------
#     # Basic Gamma-based detection
#     # --------------------------------------------------

#     candidates = detect_vortices(
#         vx, vy, params;
#         threshold = 0.7
#     )

#     @test !isempty(candidates)
#     @test any(c -> c.rotation == 1, candidates)
#     @test any(c -> c.area > 1, candidates)

#     # --------------------------------------------------
#     # Swirling-strength filtering
#     # --------------------------------------------------

#     candidates_low = detect_vortices(
#         vx, vy, params;
#         threshold = 0.7,
#         min_swirl = 0.5
#     )

#     candidates_high = detect_vortices(
#         vx, vy, params;
#         threshold = 0.7,
#         min_swirl = 1.5
#     )

#     @test !isempty(candidates_low)
#     @test isempty(candidates_high)

#     # --------------------------------------------------
#     # Morphological closing
#     # --------------------------------------------------

#     candidates_closed = detect_vortices(
#         vx, vy, params;
#         threshold = 0.7,
#         closing_radius = 1
#     )

#     @test !isempty(candidates_closed)

#     # --------------------------------------------------
#     # Minimum-area filtering
#     # --------------------------------------------------

#     candidates_all = detect_vortices(
#         vx, vy, params;
#         threshold = 0.7,
#         min_swirl = 0.5,
#         min_area = 1
#     )

#     candidates_filtered = detect_vortices(
#         vx, vy, params;
#         threshold = 0.7,
#         min_swirl = 0.5,
#         min_area = 3000
#     )

#     @test !isempty(candidates_all)
#     @test isempty(candidates_filtered)

#     # --------------------------------------------------
#     # Parameter validation
#     # --------------------------------------------------

#     @test_throws ArgumentError detect_vortices(
#         vx, vy, params; threshold = -0.1
#     )

#     @test_throws ArgumentError detect_vortices(
#         vx, vy, params; threshold = 1.1
#     )

#     @test_throws ArgumentError detect_vortices(
#         vx, vy, params; min_swirl = -1.0
#     )

#     @test_throws ArgumentError detect_vortices(
#         vx, vy, params; closing_radius = -1
#     )

#     @test_throws ArgumentError detect_vortices(
#         vx, vy, params; min_area = 0
#     )

# end


# @testset "Two counter-rotating vortices" begin

#     # Grid
#     n = 101
#     dx = 1.0
#     dy = 1.0

#     x = [(j - 51) * dx for i in 1:n, j in 1:n]
#     y = [(i - 51) * dy for i in 1:n, j in 1:n]

#     # Vortex parameters
#     sigma = 5.0
#     omega = 1.0

#     # Vortex centres
#     x1, y1 = -15.0, 0.0
#     x2, y2 =  15.0, 0.0

#     # Displacements from each vortex centre
#     dx1 = x .- x1
#     dy1 = y .- y1

#     dx2 = x .- x2
#     dy2 = y .- y2

#     # Gaussian-localised counter-rotating vortices
#     f1 = exp.(-(dx1.^2 .+ dy1.^2) ./ (2sigma^2))
#     f2 = exp.(-(dx2.^2 .+ dy2.^2) ./ (2sigma^2))

#     vx = -omega .* dy1 .* f1 .+ omega .* dy2 .* f2
#     vy =  omega .* dx1 .* f1 .- omega .* dx2 .* f2

#     # Detection parameters
#     params = GammaParameters(
#         radius = 5,
#         pixel_scale = 1.0,
#         boundary = :truncate,
#         connectivity = :eight
#     )

#     candidates = detect_vortices(
#         vx, vy, params;
#         threshold = 0.7,
#         min_swirl = 0.05,
#         closing_radius = 0,
#         min_area = 1
#     )

#     # Exactly two vortices should be detected
#     @test length(candidates) == 2

#     if length(candidates) == 2
#         # Sort by x-coordinate of centroid
#         sort!(candidates; by = c -> c.centroid[1])

#         left = candidates[1]
#         right = candidates[2]

#         # Rotation directions
#         @test left.rotation == 1
#         @test right.rotation == -1

#         # Centroids should be close to the input centres
#         @test isapprox(left.centroid[1], 36.0; atol=5.0)
#         @test isapprox(right.centroid[1], 66.0; atol=5.0)

#         @test isapprox(left.centroid[2], 51.0; atol=5.0)
#         @test isapprox(right.centroid[2], 51.0; atol=5.0)

#         # Both detections should have nonzero area and strength
#         @test left.area > 1
#         @test right.area > 1

#         @test left.peak > 0
#         @test right.peak > 0
#     end

# end



using SolarAnalysis
using Printf

function synthetic_vortices(separation; n=101, sigma=5.0, omega1=1.0, omega2=1.0)

    x = [(j - 51) for i in 1:n, j in 1:n]
    y = [(i - 51) for i in 1:n, j in 1:n]

    x1, x2 = -separation/2, separation/2

    dx1 = x .- x1
    dy1 = y
    dx2 = x .- x2
    dy2 = y

    f1 = exp.(-(dx1.^2 .+ dy1.^2) ./ (2sigma^2))
    f2 = exp.(-(dx2.^2 .+ dy2.^2) ./ (2sigma^2))

    vx = -omega1 .* dy1 .* f1 .+ omega2 .* dy2 .* f2
    vy =  omega1 .* dx1 .* f1 .- omega2 .* dx2 .* f2

    return vx, vy
end

params = GammaParameters(
    radius=5,
    pixel_scale=1.0,
    boundary=:truncate,
    connectivity=:eight
)

ratios = [0.05, 0.045, 0.04, 0.035, 0.03]

println("\nVortex strength-ratio experiment")
println("="^90)

for ratio in ratios
    vx, vy = synthetic_vortices(
        15;
        omega1=1.0,
        omega2=ratio
    )

    candidates = detect_vortices(
        vx, vy, params;
        threshold=0.7,
        min_swirl=0.05,
        closing_radius=0,
        min_area=1
    )

    sort!(candidates; by=c -> c.centroid[1])

    if length(candidates) == 2
        left, right = candidates
        @printf("%-8.3f %3d  x=(%5.1f,%5.1f)  peak=(%.3f,%.3f)  area=(%d,%d)\n",
                ratio, length(candidates),
                left.centroid[1], right.centroid[1],
                left.peak, right.peak,
                left.area, right.area)
    else
        @printf("%-10.3f %-12d\n", ratio, length(candidates))
    end

    λci = swirling_strength(vx, vy, params.pixel_scale, params.pixel_scale)

    # Left vortex centre: approximately (row=51, column=43.5)
    # Right vortex centre: approximately (row=51, column=58.5)

    println("λci left  = ", λci[51, 43])
    println("λci right = ", λci[51, 59])

    println("λci max left  = ", maximum(λci[46:56, 39:49]))
    println("λci max right = ", maximum(λci[46:56, 54:64]))
end
