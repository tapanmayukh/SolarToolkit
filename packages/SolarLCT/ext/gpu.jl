function prepare_gpu_data(
    image1::AbstractMatrix,
    image2::AbstractMatrix,
    weights::AbstractMatrix{R}
) where {R<:AbstractFloat}

    d_image1 = CUDA.CuArray{R}(image1)
    d_image2 = CUDA.CuArray{R}(image2)
    d_weights = CUDA.CuArray(weights)

    return d_image1, d_image2, d_weights

end


@inline function reflect_index(index::Int, dimension::Int)
    dimension == 1 && return 1

    period = 2 * dimension
    wrapped_index = mod(index - 1, period)

    return wrapped_index < dimension ? wrapped_index + 1 : period - wrapped_index
end


@inline function quadratic_peak_gpu(correlation_values::NTuple{9, R}) where {R<:AbstractFloat}

    center = correlation_values[5]

    coefficient_xx = (correlation_values[6] + correlation_values[4] - 2 * center) / 2
    coefficient_yy = (correlation_values[8] + correlation_values[2] - 2 * center) / 2
    coefficient_xy = (correlation_values[9] - correlation_values[7] - correlation_values[3] + correlation_values[1]) / 4
    coefficient_x  = (correlation_values[6] - correlation_values[4]) / 2
    coefficient_y  = (correlation_values[8] - correlation_values[2]) / 2

    hessian_xx = 2 * coefficient_xx
    hessian_yy = 2 * coefficient_yy

    determinant = hessian_xx * hessian_yy - coefficient_xy * coefficient_xy

    if hessian_xx >= 0 || determinant <= 0
        return zero(R), zero(R)
    end

    offset_x = (coefficient_xy * coefficient_y - hessian_yy * coefficient_x) / determinant
    offset_y = (coefficient_xy * coefficient_x - hessian_xx * coefficient_y) / determinant

    if !isfinite(offset_x) || !isfinite(offset_y) || abs(offset_x) > 1 || abs(offset_y) > 1
        return zero(R), zero(R)
    end

    return offset_x, offset_y

end


include("fused_gpu.jl")
include("two_stage_gpu.jl")


function execute_lct(
    ::SolarLCT.GPUBackend,
    image1::AbstractMatrix{T},
    image2::AbstractMatrix{T},
    weights::AbstractMatrix{R},
    params::SolarLCT.LCTParameters{R},
    execution::SolarLCT.ExecutionConfig,
    dt::R
) where {T<:AbstractFloat, R<:AbstractFloat}

    CUDA.functional() || throw(ArgumentError("CUDA is not functional on this system."))

    d_image1, d_image2, d_weights = prepare_gpu_data(image1, image2, weights)

    image_height, image_width = size(image1)

    d_dx = CUDA.CuArray{R}(undef, image_height, image_width)
    d_dy = CUDA.CuArray{R}(undef, image_height, image_width)

    if execution.gpu_algorithm == :fused
        gpu_fused_lct!(
            d_dx,
            d_dy,
            d_image1,
            d_image2,
            d_weights,
            params
        )

    elseif execution.gpu_algorithm == :two_stage
        
        nshift = 2 * params.search_radius + 1
        d_correlations = CUDA.CuArray{R}(undef, nshift * nshift, image_height, image_width)

        gpu_local_correlations!(
            d_correlations,
            d_image1,
            d_image2,
            d_weights,
            params
        )

        gpu_displacements!(
            d_dx,
            d_dy,
            d_correlations,
            params
        )

    else
        throw(ArgumentError("Unsupported GPU algorithm: $(execution.gpu_algorithm)"))
    end

    CUDA.synchronize()

    vx = Array(d_dx)
    vy = Array(d_dy)

    velocity_scale = params.pixel_scale / dt

    vx .*= velocity_scale
    vy .*= velocity_scale

    return vx, vy

end