@inline function local_correlation_gpu(
    image1,
    image2,
    weights,
    x::Int, y::Int,
    dx::Int, dy::Int,
    radius_x::Int, radius_y::Int,
    boundary::Int
)
    R = eltype(image1)

    image_height, image_width = size(image1)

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
            
            elseif boundary == 1 || boundary == 2
                if x1 < 1 || x1 > image_width || y1 < 1 || y1 > image_height || x2 < 1 || x2 > image_width || y2 < 1 || y2 > image_height
                    if boundary == 2
                        return -R(Inf), zero(R), zero(R), zero(R)
                    end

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
        return -R(Inf), zero(R), zero(R), zero(R)
    end

    covariance = sum12 - (sum1 * sum2) / weight_sum
    variance1 = sum1_squared - (sum1 * sum1) / weight_sum
    variance2 = sum2_squared - (sum2 * sum2) / weight_sum

    return covariance, variance1, variance2, weight_sum
end


@inline function correlation_value_gpu(
    image1, image2, weights,
    x, y, dx, dy,
    radius_x, radius_y,
    boundary, normalized
)
    R = eltype(image1)

    covariance, variance1, variance2, weight_sum = local_correlation_gpu(
        image1, image2, weights,
        x, y, dx, dy,
        radius_x, radius_y,
        boundary
    )

    if weight_sum <= 0
        return -R(Inf)
    elseif !normalized
        return covariance / weight_sum
    end

    denominator = sqrt(max(zero(R), variance1) * max(zero(R), variance2))

    return denominator > 0 ? covariance / denominator : -R(Inf)
end


function fused_lct_kernel!(
    dx_map, dy_map,
    image1, image2,
    weights,
    image_height::Int, image_width::Int,
    radius_x::Int, radius_y::Int,
    search_radius::Int,
    boundary::Int,
    normalized::Bool,
    subpixel::Bool
)
    R = eltype(image1)
    idx = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    total = image_height * image_width

    if idx > total
        return
    end

    y = mod(idx - 1, image_height) + 1
    x = div(idx - 1, image_height) + 1

    if boundary == 2
        margin_x = radius_x + search_radius
        margin_y = radius_y + search_radius

        if x - margin_x < 1 || x + margin_x > image_width || y - margin_y < 1 || y + margin_y > image_height
            dx_map[y, x] = R(NaN)
            dy_map[y, x] = R(NaN)
            return
        end
    end

    max_correlation = -R(Inf)
    best_dx = 0
    best_dy = 0

    for dx in -search_radius:search_radius
        for dy in -search_radius:search_radius

            value = correlation_value_gpu(
                image1, image2, weights,
                x, y, dx, dy,
                radius_x, radius_y,
                boundary, normalized
            )

            if value > max_correlation
                max_correlation = value
                best_dx = dx
                best_dy = dy
            end
        end
    end

    if !isfinite(max_correlation)
        dx_map[y, x] = zero(R)
        dy_map[y, x] = zero(R)
        return
    end

    sub_dx = zero(R)
    sub_dy = zero(R)

    if subpixel && abs(best_dx) < search_radius && abs(best_dy) < search_radius

        neighbourhood = (
            correlation_value_gpu(image1, image2, weights, x, y, best_dx - 1, best_dy - 1, radius_x, radius_y, boundary, normalized),
            correlation_value_gpu(image1, image2, weights, x, y, best_dx, best_dy - 1, radius_x, radius_y, boundary, normalized),
            correlation_value_gpu(image1, image2, weights, x, y, best_dx + 1, best_dy - 1, radius_x, radius_y, boundary, normalized),
            correlation_value_gpu(image1, image2, weights, x, y, best_dx - 1, best_dy, radius_x, radius_y, boundary, normalized),
            correlation_value_gpu(image1, image2, weights, x, y, best_dx, best_dy, radius_x, radius_y, boundary, normalized),
            correlation_value_gpu(image1, image2, weights, x, y, best_dx + 1, best_dy, radius_x, radius_y, boundary, normalized),
            correlation_value_gpu(image1, image2, weights, x, y, best_dx - 1, best_dy + 1, radius_x, radius_y, boundary, normalized),
            correlation_value_gpu(image1, image2, weights, x, y, best_dx, best_dy + 1, radius_x, radius_y, boundary, normalized),
            correlation_value_gpu(image1, image2, weights, x, y, best_dx + 1, best_dy + 1, radius_x, radius_y, boundary, normalized)
        )

        if isfinite(neighbourhood[1]) && isfinite(neighbourhood[2]) && isfinite(neighbourhood[3]) && isfinite(neighbourhood[4]) &&
            isfinite(neighbourhood[5]) && isfinite(neighbourhood[6]) && isfinite(neighbourhood[7]) && isfinite(neighbourhood[8]) && isfinite(neighbourhood[9])

            sub_dx, sub_dy = quadratic_peak_gpu(neighbourhood)
        end
    end

    dx_map[y, x] = R(best_dx) + sub_dx
    dy_map[y, x] = R(best_dy) + sub_dy

    return
end


function gpu_fused_lct!(
    dx_map,
    dy_map,
    image1,
    image2,
    weights,
    params::SolarLCT.LCTParameters
)

    image_height, image_width = size(image1)

    radius_y = size(weights, 1) ÷ 2
    radius_x = size(weights, 2) ÷ 2

    boundary = params.boundary == :truncate ? 1 : (params.boundary == :nan ? 2 : 3)

    normalized = params.correlation == :normalized

    threads = 256
    blocks = cld(image_height * image_width, threads)

    CUDA.@cuda threads=threads blocks=blocks fused_lct_kernel!(
        dx_map, dy_map,
        image1, image2,
        weights,
        image_height, image_width,
        radius_x, radius_y,
        params.search_radius,
        boundary,
        normalized,
        params.subpixel
    )

    return nothing
end