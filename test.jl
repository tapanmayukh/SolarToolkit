using SolarLCT
using CUDA
using Random
using Statistics
using Test

Random.seed!(42)

# ------------------------------------------------------------
# Synthetic images
# ------------------------------------------------------------

function bilinear_sample(image, x, y)
    Ny, Nx = size(image)

    x0 = floor(Int, x)
    y0 = floor(Int, y)

    x1 = x0 + 1
    y1 = y0 + 1

    x0 = clamp(x0, 1, Nx)
    x1 = clamp(x1, 1, Nx)
    y0 = clamp(y0, 1, Ny)
    y1 = clamp(y1, 1, Ny)

    tx = x - floor(x)
    ty = y - floor(y)

    return (1 - tx) * (1 - ty) * image[y0, x0] + tx * (1 - ty) * image[y0, x1] + (1 - tx) * ty * image[y1, x0] + tx * ty * image[y1, x1]
end

function make_shifted_images(Ny, Nx, dy, dx)

    image1 = randn(Float32, Ny, Nx)
    image2 = Matrix{Float32}(undef, Ny, Nx)

    for x in 1:Nx, y in 1:Ny
        image2[y, x] = bilinear_sample(image1, x - dx, y - dy)
    end

    return image1, image2
end

# ------------------------------------------------------------
# Execution configurations
# ------------------------------------------------------------

cpu_config = ExecutionConfig(
    backend = CPUBackend(),
    cpu_threaded = false
)

fused_config = ExecutionConfig(
    backend = GPUBackend(),
    gpu_algorithm = :fused,
)

two_stage_config = ExecutionConfig(
    backend = GPUBackend(),
    gpu_algorithm = :two_stage,
)

# ------------------------------------------------------------
# Comparison helper
# ------------------------------------------------------------

function compare_results(vx_reference, vy_reference, vx, vy)
    valid_reference = isfinite.(vx_reference) .& isfinite.(vy_reference)
    valid = isfinite.(vx) .& isfinite.(vy)

    @test valid == valid_reference

    if !any(valid_reference)
        return
    end

    @test maximum(abs.(vx[valid_reference] .- vx_reference[valid_reference])) < 1f-4
    @test maximum(abs.(vy[valid_reference] .- vy_reference[valid_reference])) < 1f-4
end

function median_displacement(vx, vy, params)
    valid = isfinite.(vx) .* isfinite.(vy)

    scale = params.pixel_scale / params.cadence

    return median(vx[valid]) / scale, median(vy[valid]) / scale
end

function displacement_counts(vx, vy, params)
    scale = params.pixel_scale / params.cadence
    counts = Dict{Tuple{Float64, Float64}, Int}()

    for i in eachindex(vx, vy)
        if isfinite(vx[i]) && isfinite(vy[i])
            d = (round(vx[i] / scale, digits=3), round(vy[i] / scale, digits=3))
            counts[d] = get(counts, d, 0) + 1
        end
    end

    return sort(collect(counts), by=last, rev=true)
end

# ------------------------------------------------------------
# Correctness tests
# ------------------------------------------------------------

@testset "SolarLCT GPU correctness" begin
    
    Ny, Nx = 128, 128

    test_cases = [
        (dx=2.0, dy=-3.0, subpixel=false, boundary=:nan, correlation=:covariance),
        (dx=2.0, dy=-3.0, subpixel=true, boundary=:nan, correlation=:covariance),
        (dx=1.35, dy=-2.4, subpixel=true, boundary=:nan, correlation=:covariance),
        (dx=1.35, dy=-2.4, subpixel=true, boundary=:truncate, correlation=:covariance),
        (dx=1.35, dy=-2.4, subpixel=true, boundary=:reflect, correlation=:covariance),
        (dx=1.35, dy=-2.4, subpixel=true, boundary=:nan, correlation=:normalized),
    ]

    for (case_number, case) in enumerate(test_cases)

        println("\nTest case $case_number: $case")

        image1, image2 = make_shifted_images(Ny, Nx, case.dy, case.dx)

        params = LCTParameters(
            sigma = 2.0f0,
            truncate = 3.0f0,
            search_radius = 4,
            pixel_scale = 27.0f0,
            cadence = 15.0f0,
            subpixel = case.subpixel,
            boundary = case.boundary,
            correlation = case.correlation
        )

        vx_cpu, vy_cpu = lct(image1, image2, params; execution = cpu_config)
        vx_fused, vy_fused = lct(image1, image2, params; execution = fused_config)
        vx_two_stage, vy_two_stage = lct(image1, image2, params; execution = two_stage_config)

        @testset "Fused GPU vs CPU" begin
            compare_results(vx_cpu, vy_cpu, vx_fused, vy_fused)
        end

        @testset "Two-stage GPU vs CPU" begin
            compare_results(vx_cpu, vy_cpu, vx_two_stage, vy_two_stage)
        end

        @testset "Fused GPU vs Two-stage GPU" begin
            compare_results(vx_fused, vy_fused, vx_two_stage, vy_two_stage)
        end

        dx_cpu, dy_cpu = median_displacement(vx_cpu, vy_cpu, params)
        dx_fused, dy_fused = median_displacement(vx_fused, vy_fused, params)
        dx_two_stage, dy_two_stage = median_displacement(vx_two_stage, vy_two_stage, params)

        println("\tExpected displacement: (dx, dy) = ($(case.dx), $(case.dy))")
        println("\tCPU displacement: (dx, dy) = ($(dx_cpu), $(dy_cpu))")
        println("\tFused GPU displacement: (dx, dy) = ($(dx_fused), $(dy_fused))")
        println("\tTwo-stage GPU displacement: (dx, dy) = ($(dx_two_stage), $(dy_two_stage))")

        y, x = 100, 100
        println("\n")

        scale = params.pixel_scale / params.cadence
        println("\tCPU pixel: (vx, vy) = ($(vx_cpu[y, x] / scale), $(vy_cpu[y, x] / scale))")
        println("\tFused GPU pixel: (vx, vy) = ($(vx_fused[y, x] / scale), $(vy_fused[y, x] / scale))")
        println("\tTwo-stage GPU pixel: (vx, vy) = ($(vx_two_stage[y, x] / scale), $(vy_two_stage[y, x] / scale))")

        if case_number == 1
            println("\n")
            println("\tCPU displacement distribution:")
            display(displacement_counts(vx_cpu, vy_cpu, params))
        elseif case_number == 2
            difference = abs.(vx_fused .- vx_cpu)
            difference[.!isfinite.(difference)] .= 0

            idx = argmax(difference)
            y, x = Tuple(idx)

            println("\nMaximum difference at: ", (x, y))
            println("\tCPU: ", vx_cpu[y, x])
            println("\tGPU: ", vx_fused[y, x])
            println("\tDifference: ", difference[y, x])
        end
    end
end

# ------------------------------------------------------------
# Benchmarking
# ------------------------------------------------------------

# function benchmark_lct(image1, image2, params, config; warmup=3, repetitions=7)

#     for _ in 1:warmup
#         lct(image1, image2, params; execution = config)
#         CUDA.synchronize()
#     end

#     times = Float64[]

#     for _ in 1:repetitions
#         GC.gc()

#         CUDA.synchronize()
#         elapsed = @elapsed begin
#             lct(image1, image2, params; execution = config)
#             CUDA.synchronize()
#         end

#         push!(times, elapsed)
#     end

#     return median(times), minimum(times)
# end

# println("\n\n===============================")
# println("GPU PERFORMANCE BENCHMARK")
# println("===============================")

# benchmark_sizes = [
#     (400, 400),
#     (1200, 1200)
# ]

# search_radii = [3, 5]

# for (Ny, Nx) in benchmark_sizes

#     println("\nImage size: $(Ny) × $(Nx)")
    
#     image1 = randn(Float32, Ny, Nx)
#     image2 = circshift(image1, (-1, 1))

#     for radius in search_radii

#         params = LCTParameters(
#             sigma = 2.0f0,
#             truncate = 3.0f0,
#             search_radius = radius,
#             pixel_scale = 27.0f0,
#             cadence = 15.0f0,
#             subpixel = true,
#             boundary = :nan,
#             correlation = :covariance
#         )

#         println("\nSearch radius: $radius")

#         fused_median, fused_minimum = benchmark_lct(image1, image2, params, fused_config)
#         two_stage_median, two_stage_minimum = benchmark_lct(image1, image2, params, two_stage_config)

#         println("\tFused:")
#         println("\t\tMedian: $(round(fused_median, digits=4)) s")
#         println("\t\tMinimum: $(round(fused_minimum, digits=4)) s")

#         println("\tTwo-stage:")
#         println("\t\tMedian: $(round(two_stage_median, digits=4)) s")
#         println("\t\tMinimum: $(round(two_stage_minimum, digits=4)) s")

#         println("\tSpeed ration (two-stage / fused): $(round(two_stage_median / fused_median, digits=4))×")
#     end
# end