using SolarLCT
using CUDA
using Random
using Statistics

Random.seed!(42)

Ny, Nx = 128, 128
image1 = randn(Float32, Ny, Nx)

expected_dx = 2
expected_dy = -3

image2 = circshift(image1, (expected_dy, expected_dx))

params = LCTParameters(
    sigma = 2.0f0,
    truncate = 3.0f0,
    search_radius = 4,
    pixel_scale = 27.0f0,
    cadence = 15.0f0,
    subpixel = false,
    boundary = :nan,
    correlation = :covariance
)

cpu_config = ExecutionConfig(
    backend = CPUBackend(),
    cpu_threaded = false,
)

gpu_config = ExecutionConfig(
    backend = GPUBackend(),
    gpu_algorithm = :fused
)

vx_cpu, vy_cpu = lct(image1, image2, params; execution=cpu_config)
vx_gpu, vy_gpu = lct(image1, image2, params; execution=gpu_config)

valid = isfinite.(vx_cpu) .& isfinite.(vy_cpu)

cpu_gpu_error_x = maximum(abs.(vx_cpu[valid] .- vx_gpu[valid]))
cpu_gpu_error_y = maximum(abs.(vy_cpu[valid] .- vy_gpu[valid]))

expected_vx = expected_dx * params.pixel_scale / params.cadence
expected_vy = expected_dy * params.pixel_scale / params.cadence

println("Expected velocity:")
println("\tvx: $expected_vx")
println("\tvy: $expected_vy")

println("\nMedian recovered velocity (CPU):")
println("\tvx: $(median(vx_cpu[valid]))")
println("\tvy: $(median(vy_cpu[valid]))")

println("\nMedian recovered velocity (GPU):")
println("\tvx: $(median(vx_gpu[valid]))")
println("\tvy: $(median(vy_gpu[valid]))")

println("\nCPU-GPU maximum difference:")
println("\tvx: $cpu_gpu_error_x")
println("\tvy: $cpu_gpu_error_y")
