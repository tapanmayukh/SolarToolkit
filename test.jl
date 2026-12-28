using Test
using SolarLCT
using SolarObservations
using Random
using CUDA

@testset "Workspace element-type compatibility" begin
    image = rand(Float32, 32, 32)
    params = LCTParameters(sigma=2.0f0)
    execution = ExecutionConfig(backend=CPUBackend())

    workspace = SolarLCT.create_workspace(
        CPUBackend(), image, params, execution
    )

    wrong_type_image = rand(Float64, 32, 32)

    @test_throws ArgumentError SolarLCT.execute_lct!(
        CPUBackend(), workspace,
        wrong_type_image, wrong_type_image,
        params, execution, 1.0
    )
end

@testset "GPU workspace element-type compatibility" begin
    if CUDA.functional()
        image = rand(Float32, 32, 32)
        wrong_type_image = rand(Float64, 32, 32)

        params = LCTParameters(sigma=2.0f0)
        execution = ExecutionConfig(
            backend=GPUBackend(),
            gpu_algorithm=:two_stage
        )

        workspace = SolarLCT.create_workspace(
            GPUBackend(), image, params, execution
        )

        @test_throws ArgumentError SolarLCT.execute_lct!(
            GPUBackend(), workspace,
            wrong_type_image, wrong_type_image,
            params, execution, 1.0
        )
    end
end