function find_displacement(
    image1::AbstractMatrix,
    image2::AbstractMatrix,
    weights::AbstractMatrix{R},
    x::Int,
    y::Int,
    search_radius::Int;
    subpixel::Bool = true,
    subpixel_method::Symbol = :quadratic,
    boundary::Symbol = :truncate
) where {R<:AbstractFloat}

    radius_y = size(weights, 1) ÷ 2
    radius_x = size(weights, 2) ÷ 2

    if boundary == :nan

        margin_x = radius_x + search_radius
        margin_y = radius_y + search_radius

        image_height, image_width = size(image1)

        if x - margin_x < 1 || x + margin_x > image_width || y - margin_y < 1 || y + margin_y > image_height
            return R(NaN), R(NaN)
        end
    end
    
    max_correlation = -R(Inf)
    best_dx = 0
    best_dy = 0

    for dx in -search_radius:search_radius
        for dy in -search_radius:search_radius

            correlation_value = local_correlation(image1, image2, weights, x, y, dx, dy; boundary=boundary)

            if correlation_value > max_correlation
                max_correlation = correlation_value
                best_dx = dx
                best_dy = dy
            end
        end
    end

    if !isfinite(max_correlation)
        return zero(R), zero(R)
    end

    if subpixel && abs(best_dx) < search_radius && abs(best_dy) < search_radius
        
        if subpixel_method === :quadratic
            neighbourhood = (
                local_correlation(image1, image2, weights, x, y, best_dx-1, best_dy-1; boundary=boundary),
                local_correlation(image1, image2, weights, x, y, best_dx, best_dy-1; boundary=boundary),
                local_correlation(image1, image2, weights, x, y, best_dx+1, best_dy-1; boundary=boundary),
                local_correlation(image1, image2, weights, x, y, best_dx-1, best_dy; boundary=boundary),
                local_correlation(image1, image2, weights, x, y, best_dx, best_dy; boundary=boundary),
                local_correlation(image1, image2, weights, x, y, best_dx+1, best_dy; boundary=boundary),
                local_correlation(image1, image2, weights, x, y, best_dx-1, best_dy+1; boundary=boundary),
                local_correlation(image1, image2, weights, x, y, best_dx, best_dy+1; boundary=boundary),
                local_correlation(image1, image2, weights, x, y, best_dx+1, best_dy+1; boundary=boundary)
            )

            if all(isfinite, neighbourhood)
                sub_dx, sub_dy = subpixel_peak(Val(:quadratic), neighbourhood)
                
                best_dx += sub_dx
                best_dy += sub_dy
            end
        
        else
            throw(ArgumentError("Unsupported subpixel method: $subpixel_method"))
        end
    end

    return best_dx, best_dy
end


function lct(
    image1::AbstractMatrix{T},
    image2::AbstractMatrix{T},
    params::LCTParameters = LCTParameters();
    dt::Real = params.cadence,
    execution::ExecutionConfig = ExecutionConfig()
) where {T<:AbstractFloat}

    validate_parameters(params)

    isfinite(dt) && dt > 0 || throw(ArgumentError("Cadence must be finite and positive."))
    size(image1) == size(image2) || throw(ArgumentError("Input images must have identical dimensions."))

    R = promote_type(eltype(image1), typeof(params.sigma))
    work_params = convert_parameters(R, params)

    weights = gaussian_kernel(work_params)

    return execute_lct(execution.backend, image1, image2, weights, work_params, execution, R(dt))

end