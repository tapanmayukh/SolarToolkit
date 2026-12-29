@inline function correlation_at(
    correlations,
    x::Int,
    y::Int,
    dx::Int,
    dy::Int,
    radius::Int,
    nshift::Int
)
    s = (dx + radius) * nshift + (dy + radius) + 1
    return correlations[s, y, x]

end


function local_correlation_kernel!(
    correlations,
    image1,
    image2,
    weights,
    image_width::Int,
    image_height::Int,
    radius_x::Int,
    radius_y::Int,
    search_radius::Int,
    boundary::Int
)
    R = eltype(image1)

    idx = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x

    nshift = 2 * search_radius + 1
    total = nshift * nshift * image_height * image_width

    if idx > total
        return
    end

    s = mod(idx - 1, nshift * nshift) + 1
    pixel = div(idx - 1, nshift * nshift)

    y = mod(pixel, image_height) + 1
    x = div(pixel, image_height) + 1

    dy = mod(s - 1, nshift) - search_radius
    dx = div(s - 1, nshift) - search_radius

    if boundary == 2
        margin_x = radius_x + search_radius
        margin_y = radius_y + search_radius

        if x - margin_x < 1 || x + margin_x > image_width || y - margin_y < 1 || y + margin_y > image_height
            
            correlations[s, y, x] = R(NaN)
            return

        end
    end

    weight_sum = zero(R)
    sum1 = zero(R)
    sum2 = zero(R)
    sum1_squared = zero(R)
    sum2_squared = zero(R)
    sum12 = zero(R)

    for i in -radius_x:radius_x
        for j in -radius_y:radius_y

            x1, y1 = x + i, y + j
            x2, y2 = x1 + dx, y1 + dy

            if boundary == 3
                x1 = reflect_index(x1, image_width)
                y1 = reflect_index(y1, image_height)
                x2 = reflect_index(x2, image_width)
                y2 = reflect_index(y2, image_height)
            
            elseif boundary == 1
                if x1 < 1 || x1 > image_width || y1 < 1 || y1 > image_height || x2 < 1 || x2 > image_width || y2 < 1 || y2 > image_height
                    continue
                end
            end

            weight = weights[j + radius_y + 1, i + radius_x + 1]

            value1 = image1[y1, x1]
            value2 = image2[y2, x2]

            weight_sum += weight
            sum1 += weight * value1
            sum2 += weight * value2
            sum1_squared += weight * value1 * value1
            sum2_squared += weight * value2 * value2
            sum12 += weight * value1 * value2
        end
    end

    if weight_sum <= 0
        correlations[s, y, x] = -R(Inf)
        return
    end

    covariance = sum12 - (sum1 * sum2) / weight_sum

    variance1 = sum1_squared - (sum1 * sum1) / weight_sum
    variance2 = sum2_squared - (sum2 * sum2) / weight_sum

    denominator = sqrt(max(zero(R), variance1) * max(zero(R), variance2))

    correlations[s, y, x] = denominator > 0 ? covariance / denominator : -R(Inf)

    return
end


function gpu_local_correlations!(
    correlations,
    image1,
    image2,
    weights,
    params::SolarLCT.LCTParameters
)

    image_height, image_width = size(image1)

    radius_y = size(weights, 1) ÷ 2
    radius_x = size(weights, 2) ÷ 2

    boundary = if params.boundary == :truncate
        1
    elseif params.boundary == :nan
        2
    elseif params.boundary == :reflect
        3
    else
        throw(ArgumentError("Unsupported boundary condition: $(params.boundary)"))
    end

    nshift = 2 * params.search_radius + 1
    total = nshift * nshift * image_height * image_width

    threads = 256
    blocks = cld(total, threads)

    CUDA.@cuda threads=threads blocks=blocks local_correlation_kernel!(
        correlations,
        image1,
        image2,
        weights,
        image_width,
        image_height,
        radius_x,
        radius_y,
        params.search_radius,
        boundary
    )

    return correlations

end


function displacement_kernel!(
    dx_map, dy_map,
    correlations,
    image_height::Int, image_width::Int,
    search_radius::Int,
    boundary::Int,
    subpixel::Bool,
    subpixel_method::Symbol
)

    R = eltype(dx_map)

    idx = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    total = image_height * image_width

    if idx > total
        return
    end

    y = mod(idx - 1, image_height) + 1
    x = div(idx - 1, image_height) + 1

    if boundary == 2
        if !isfinite(correlations[1, y, x])
            dx_map[y, x] = R(NaN)
            dy_map[y, x] = R(NaN)
            return
        end
    end

    nshift = 2 * search_radius + 1

    max_correlation = -R(Inf)
    best_dx = 0
    best_dy = 0

    for dx in -search_radius:search_radius
        for dy in -search_radius:search_radius

            value = correlation_at(correlations, x, y, dx, dy, search_radius, nshift)

            if value > max_correlation
                max_correlation = value
                best_dx = dx
                best_dy = dy
            end
        end
    end

    sub_dx = zero(R)
    sub_dy = zero(R)

    if subpixel && isfinite(max_correlation) && abs(best_dx) < search_radius && abs(best_dy) < search_radius

        neighbourhood = (
            correlation_at(correlations, x, y, best_dx - 1, best_dy - 1, search_radius, nshift),
            correlation_at(correlations, x, y, best_dx, best_dy - 1, search_radius, nshift),
            correlation_at(correlations, x, y, best_dx + 1, best_dy - 1, search_radius, nshift),
            correlation_at(correlations, x, y, best_dx - 1, best_dy, search_radius, nshift),
            correlation_at(correlations, x, y, best_dx, best_dy, search_radius, nshift),
            correlation_at(correlations, x, y, best_dx + 1, best_dy, search_radius, nshift),
            correlation_at(correlations, x, y, best_dx - 1, best_dy + 1, search_radius, nshift),
            correlation_at(correlations, x, y, best_dx, best_dy + 1, search_radius, nshift),
            correlation_at(correlations, x, y, best_dx + 1, best_dy + 1, search_radius, nshift)
        )

        if isfinite(neighbourhood[1]) && isfinite(neighbourhood[2]) && isfinite(neighbourhood[3]) && isfinite(neighbourhood[4]) &&
            isfinite(neighbourhood[5]) && isfinite(neighbourhood[6]) && isfinite(neighbourhood[7]) && isfinite(neighbourhood[8]) && isfinite(neighbourhood[9])

            sub_dx, sub_dy = if subpixel_method === :quadratic
                subpixel_peak_gpu(Val(:quadratic), neighbourhood)
            else
                throw(ArgumentError("Unsupported subpixel method: $subpixel_method"))
            end
        end
    end

    dx_map[y, x] = R(best_dx) + sub_dx
    dy_map[y, x] = R(best_dy) + sub_dy

    return

end


function gpu_displacements!(
    dx_map,
    dy_map,
    correlations,
    params::SolarLCT.LCTParameters
)

    image_height, image_width = size(dx_map)

    boundary = params.boundary == :truncate ? 1 : (params.boundary == :nan ? 2 : 3)

    threads = 256
    blocks = cld(image_height * image_width, threads)

    CUDA.@cuda threads=threads blocks=blocks displacement_kernel!(
        dx_map,
        dy_map,
        correlations,
        image_height,
        image_width,
        params.search_radius,
        boundary,
        params.subpixel,
        params.subpixel_method
    )

    return dx_map, dy_map
end