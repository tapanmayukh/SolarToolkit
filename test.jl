using SolarAnalysis
using BenchmarkTools
using Random
using Printf

Random.seed!(42)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

const SIZES = [
    (200, 200),
    (512, 512),
    (1024, 1024)
]

const RADII = [3, 5, 10]

const PIXEL_SCALE = 27.0

# --------------------------------------------------
# Benchmark function
# --------------------------------------------------

function benchmark_gamma()
    println("\nGamma Detection Benchmark")
    println("="^75)

    println(
        @sprintf("%-12s %-8s %-14s %-14s %-12s",
                 "Size", "Radius", "Median (ms)",
                 "Min (ms)", "Alloc (MiB)")
    )

    println("-"^75)

    for (nx, ny) in SIZES

        vx = randn(Float32, nx, ny)
        vy = randn(Float32, nx, ny)

        for radius in RADII

            params = GammaParameters(
                radius = radius,
                pixel_scale = PIXEL_SCALE
            )

            # Warm-up
            compute_gamma(vx, vy, params)

            # Benchmark
            trial = @benchmark compute_gamma(
                $vx, $vy, $params
            ) samples=20 seconds=5

            median_ms = median(trial).time / 1e6
            min_ms = minimum(trial).time / 1e6
            alloc_mib = median(trial).memory / 1024^2

            println(
                @sprintf("%4d x %-6d %-8d %-14.3f %-14.3f %-12.3f",
                         nx, ny, radius,
                         median_ms, min_ms, alloc_mib)
            )
        end
    end

    println("="^75)
end

benchmark_gamma()
