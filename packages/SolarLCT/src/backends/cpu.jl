function compute_column!(
    vx::Matrix{R},
    vy::Matrix{R},
    image1::AbstractMatrix,
    image2::AbstractMatrix,
    weights::AbstractMatrix{R},
    params::LCTParameters{R},
    x::Int,
    velocity_scale::R
) where {R<:AbstractFloat}

    for y in axes(image1, 1)

        dx, dy = find_displacement(
            image1, image2, weights,
            x, y, params.search_radius;
            subpixel = params.subpixel,
            boundary = params.boundary,
            correlation = params.correlation
        )

        vx[y, x] = dx * velocity_scale
        vy[y, x] = dy * velocity_scale

    end

    return nothing
end


function execute_lct(
    ::CPUBackend,
    image1::AbstractMatrix,
    image2::AbstractMatrix,
    weights::AbstractMatrix{R},
    params::LCTParameters{R},
    execution::ExecutionConfig
) where {R<:AbstractFloat}

    image_height, image_width = size(image1)

    vx = Matrix{R}(undef, image_height, image_width)
    vy = Matrix{R}(undef, image_height, image_width)

    velocity_scale = params.pixel_scale / params.cadence

    if execution.cpu_threaded
        Threads.@threads for x in 1:image_width
            compute_column!(vx, vy, image1, image2, weights, params, x, velocity_scale)
        end
    else
        for x in 1:image_width
            compute_column!(vx, vy, image1, image2, weights, params, x, velocity_scale)
        end
    end

    return vx, vy
end