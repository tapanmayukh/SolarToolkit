function find_displacement(
    image1::AbstractMatrix,
    image2::AbstractMatrix,
    weights::AbstractMatrix{R},
    x::Int,
    y::Int,
    search_radius::Int;
    subpixel::Bool = true,
    boundary::Symbol = :truncate,
    correlation::Symbol = :covariance
) where {R<:AbstractFloat}

    radius_y = size(weights, 1) ÷ 2
    radius_x = size(weights, 2) ÷ 2

    if boundary == :nan

        margin_x = radius_x + search_radius
        margin_y = radius_y + search_radius

        Ny, Nx = size(image1)

        if x - margin_x < 1 || x + margin_x > Nx || y - margin_y < 1 || y + margin_y > Ny
            return R(NaN), R(NaN)
        end
    end
    
    max_correlation = -R(Inf)
    best_dx = 0
    best_dy = 0

    for dx in -search_radius:search_radius
        for dy in -search_radius:search_radius

            correlation = local_correlation(image1, image2, weights, x, y, dx, dy; boundary=boundary, correlation=correlation)

            if correlation > max_correlation
                max_correlation = correlation
                best_dx = dx
                best_dy = dy
            end
        end
    end

    if subpixel && abs(best_dx) < search_radius && abs(best_dy) < search_radius
        
        neighbourhood = (
            local_correlation(image1, image2, weights, x, y, best_dx-1, best_dy-1; boundary=boundary, correlation=correlation),
            local_correlation(image1, image2, weights, x, y, best_dx, best_dy-1; boundary=boundary, correlation=correlation),
            local_correlation(image1, image2, weights, x, y, best_dx+1, best_dy-1; boundary=boundary, correlation=correlation),
            local_correlation(image1, image2, weights, x, y, best_dx-1, best_dy; boundary=boundary, correlation=correlation),
            local_correlation(image1, image2, weights, x, y, best_dx, best_dy; boundary=boundary, correlation=correlation),
            local_correlation(image1, image2, weights, x, y, best_dx+1, best_dy; boundary=boundary, correlation=correlation),
            local_correlation(image1, image2, weights, x, y, best_dx-1, best_dy+1; boundary=boundary, correlation=correlation),
            local_correlation(image1, image2, weights, x, y, best_dx, best_dy+1; boundary=boundary, correlation=correlation),
            local_correlation(image1, image2, weights, x, y, best_dx+1, best_dy+1; boundary=boundary, correlation=correlation)
        )

        sub_dx, sub_dy = quadratic_peak(neighbourhood)
        best_dx += sub_dx
        best_dy += sub_dy
    end

    return best_dx, best_dy
end


function compute_column!(
    vx::Matrix{R},
    vy::Matrix{R},
    image1::AbstractMatrix,
    image2::AbstractMatrix,
    weights::AbstractMatrix{R},
    params::LCTParameters,
    x::Int,
    velocity_scale::R
) where {R<:AbstractFloat}

    Ny = size(image1, 1)

    for y in 1:Ny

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


function lct(
    image1::AbstractMatrix{T},
    image2::AbstractMatrix{T},
    params::LCTParameters = LCTParameters();
    execution::ExecutionConfig = ExecutionConfig()
) where {T<:AbstractFloat}

    validate_parameters(params)

    size(image1) == size(image2) || throw(ArgumentError("Input images must have identical dimensions."))

    execution.backend == :cpu || throw(ArgumentError("Only the CPU backend is currently implemented."))

    Ny, Nx = size(image1)

    R = promote_type(eltype(image1), typeof(params.sigma))
    work_params = convert_parameters(R, params)

    weights = gaussian_kernel(work_params)

    vx = Matrix{R}(undef, Ny, Nx)
    vy = Matrix{R}(undef, Ny, Nx)

    velocity_scale = work_params.pixel_scale / work_params.cadence

    if execution.threaded
        Threads.@threads for x in 1:Nx
            compute_column!(vx, vy, image1, image2, weights, work_params, x, velocity_scale)
        end
    else
        for x in 1:Nx
            compute_column!(vx, vy, image1, image2, weights, work_params, x, velocity_scale)
        end
    end

    return vx, vy
end