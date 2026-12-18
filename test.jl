using Test
using SolarLCT
using SolarObservations
using CUDA

function make_test_frames(
    height::Int=64,
    width::Int=64,
    nframes::Int=5
)
    frames = Array{Float32}(undef, height, width, nframes)

    # Smooth, non-periodic texture with enough structure for LCT.
    for k in 1:nframes, y in 1:height, x in 1:width
        frames[y, x, k] =
            sin(0.17f0 * x + 0.11f0 * y - 0.08f0 * k) +
            0.5f0 * cos(0.07f0 * x - 0.19f0 * y + 0.05f0 * k) +
            0.2f0 * sin(0.13f0 * x + 0.23f0 * y)
    end

    return frames
end

@testset "SolarObservations LCT integration" begin

    frames = make_test_frames()
    params = LCTParameters(
        sigma=2.0,
        search_radius=3,
        pixel_scale=27.0,
        cadence=15.0,
        subpixel=true,
        boundary=:nan
    )

    uniform_times = 100.0 .+ (0:4) .* params.cadence
    irregular_times = [100.0, 115.0, 130.0, 160.0, 175.0]

    cpu = ExecutionConfig(
        backend=CPUBackend(),
        cpu_threaded=false
    )

    @testset "CPU uniform cadence" begin
        result = process_lct(frames, params; start_time=100.0)

        @test size(result.vx) == (64, 64, 4)
        @test size(result.vy) == (64, 64, 4)
        @test result.times ≈ [107.5, 122.5, 137.5, 152.5]

        for i in 1:4
            reference = lct(
                @view(frames[:, :, i]),
                @view(frames[:, :, i+1]),
                params;
                execution=cpu
            )

            @test isapprox(result.vx[:, :, i], reference[1]; nans=true)
            @test isapprox(result.vy[:, :, i], reference[2]; nans=true)
        end
    end

    @testset "CPU irregular cadence" begin
        result = process_lct(frames, irregular_times, params; execution=cpu)

        @test result.times ≈ [107.5, 122.5, 145.0, 167.5]

        for i in 1:4
            dt = irregular_times[i+1] - irregular_times[i]

            reference = lct(
                @view(frames[:, :, i]),
                @view(frames[:, :, i+1]),
                params;
                dt=dt,
                execution=cpu
            )

            @test isapprox(result.vx[:, :, i], reference[1]; nans=true)
            @test isapprox(result.vy[:, :, i], reference[2]; nans=true)
        end
    end

    if CUDA.functional()
        for algorithm in (:fused, :two_stage)
            gpu = ExecutionConfig(
                backend=GPUBackend(),
                gpu_algorithm=algorithm
            )

            @testset "GPU $algorithm uniform cadence" begin
                result = process_lct(frames, params; execution=gpu)

                @test size(result.vx) == (64, 64, 4)
                @test size(result.vy) == (64, 64, 4)
                @test result.times ≈ [7.5, 22.5, 37.5, 52.5]

                for i in 1:4
                    reference = lct(
                        @view(frames[:, :, i]),
                        @view(frames[:, :, i+1]),
                        params;
                        execution=gpu
                    )

                    @test isapprox(result.vx[:, :, i], reference[1]; atol=1e-4, nans=true)
                    @test isapprox(result.vy[:, :, i], reference[2]; atol=1e-4, nans=true)
                end
            end

            @testset "GPU $algorithm irregular cadence" begin
                result = process_lct(
                    frames,
                    irregular_times,
                    params;
                    execution=gpu
                )

                @test result.times ≈ [107.5, 122.5, 145.0, 167.5]

                for i in 1:4
                    dt = irregular_times[i+1] - irregular_times[i]

                    reference = lct(
                        @view(frames[:, :, i]),
                        @view(frames[:, :, i+1]),
                        params;
                        dt=dt,
                        execution=gpu
                    )

                    @test isapprox(result.vx[:, :, i], reference[1]; atol=1e-4, nans=true)
                    @test isapprox(result.vy[:, :, i], reference[2]; atol=1e-4, nans=true)
                end
            end
        end
    else
        @info "CUDA is not functional; skipping GPU integration tests."
    end
end
