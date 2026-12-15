function prepare_gpu_data(
    image1::AbstractMatrix,
    image2::AbstractMatrix,
    weights::AbstractMatrix{R}
) where {R<:AbstractFloat}

    CUDA.functional() || throw(ArgumentError("CUDA is not functional on this system."))

    d_image1 = CUDA.CuArray{R}(image1)
    d_image2 = CUDA.CuArray{R}(image2)
    d_weights = CUDA.CuArray(weights)

    return d_image1, d_image2, d_weights

end


@inline function reflect_index(i, n)
    n == 1 && return 1

    period = 2 * n - 2
    k = mod(i - 1, period)

    return k < n ? k + 1 : period - k + 1
end


@inline function correlation_at(
    correlations,
    x, y, dx, dy,
    radius, nshift
)

    s = (dx + radius) * nshift + (dy + radius) + 1
    return correlations[s, y, x]

end


function displacement_kernel!(
    dx_map, dy_map,
    correlations,
    Ny::Int, Nx::Int,
    search_radius::Int,
    boundary::Int,
    normalized::Bool
)

    R = eltype(dx_map)

    idx = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    total = Ny * Nx

    if idx > total
        return
    end

    y = mod(idx - 1, Ny) + 1
    x = div(idx - 1, Ny) + 1

    if boundary == 2
        margin = search_radius + (size(correlations, 1) > 0 ? (0) : 0)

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

    for ox in -search_radius:search_radius
        for oy in -search_radius:search_radius

            value = correlation_at(correlations, x, y, ox, oy, search_radius, nshift)

            if value > max_correlation
                max_correlation = value
                best_dx = ox
                best_dy = oy
            end
        end
    end

    sub_dx = zero(R)
    sub_dy = zero(R)

    if subpixel && isfinite(max_correlation) && abs(best_dx) < search_radius && abs(best_dy) < search_radius

        neighbourhood = ntuple(9) do k
            ox = mod(k - 1, 3) - 1
            oy = div(k - 1, 3) - 1

            correlation_at(correlations, x, y, best_dx + ox, best_dy + oy, search_radius, nshift)
        end

        if all(isfinite, neighbourhood)
            sub_dx, sub_dy = quadratic_peak_gpu(neighbourhood)
        end
    end

    dx_map[y, x] = R(best_dx) + sub_dx
    dy_map[y, x] = R(best_dy) + sub_dy

    return

end


@inline function quadratic_peak_gpu(C::NTuple{9, R}) where {R}

    a = (C[6] + C[4] - 2 * C[5]) / 2
    b = (C[8] + C[2] - 2 * C[5]) / 2
    c = (C[9] - C[7] - C[3] + C[1]) / 4
    d = (C[6] - C[4]) / 2
    e = (C[8] - C[2]) / 2

    h11 = 2 * a
    h22 = 2 * b

    determinant = h11 * h22 - c * c

    if h11 >= 0 || determinant <= 0
        return zero(R), zero(R)
    end

    u = (c * e - h22 * d) / determinant
    v = (c * d - h11 * e) / determinant

    if !isfinite(u) || !isfinite(v) || abs(u) > 1 || abs(v) > 1
        return zero(R), zero(R)
    end

    return u, v

end


function local_correlation_kernel!(
    correlations,
    image1,
    image2,
    weights,
    Nx::Int,
    Ny::Int,
    radius_x::Int,
    radius_y::Int,
    search_radius::Int,
    boundary::Int,
    normalized::Bool
)
    R = eltype(image1)

    idx = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x

    nshift = 2 * search_radius + 1
    total = nshift * nshift * Ny * Nx

    if idx > total
        return
    end

    s = mod(idx - 1, nshift * nshift) + 1
    pixel = div(idx - 1, nshift * nshift)

    y = mod(pixel, Ny) + 1
    x = div(pixel, Ny) + 1

    dy = mod(s - 1, nshift) - search_radius
    dx = div(s - 1, nshift) - search_radius

    if boundary == 2
        margin_x = radius_x + search_radius
        margin_y = radius_y + search_radius

        if x - margin_x < 1 || x + margin_x > Nx || y - margin_y < 1 || y + margin_y > Ny
            
            correlations[s, y, x] = R(NaN)
            return

        end
    end

    weight_sum = zero(R)
    sum1 = zero(R)
    sum2 = zero(R)
    sum1_sq = zero(R)
    sum2_sq = zero(R)
    sum12 = zero(R)

    for i in -radius_x:radius_x
        for j in -radius_y:radius_y

            x1, y1 = x + i, y + j
            x2, y2 = x1 + dx, y1 + dy

            if boundary == 3
                x1 = reflect_index(x1, Nx)
                y1 = reflect_index(y1, Ny)
                x2 = reflect_index(x2, Nx)
                y2 = reflect_index(y2, Ny)
            
            elseif boundary == 1
                if x1 < 1 || x1 > Nx || y1 < 1 || y1 > Ny || x2 < 1 || x2 > Nx || y2 < 1 || y2 > Ny
                    continue
                end
            end

            w = weights[j + radius_y + 1, i + radius_x + 1]

            a = image1[y1, x1]
            b = image2[y2, x2]

            weight_sum += w
            sum1 += w * a
            sum2 += w * b
            sum1_sq += w * a * a
            sum2_sq += w * b * b
            sum12 += w * a * b
        end
    end

    if weight_sum <= 0
        correlations[s, y, x] = -R(Inf)
        return
    end

    covariance = sum12 - (sum1 * sum2) / weight_sum

    if normalized
        variance1 = sum1_sq - (sum1 * sum1) / weight_sum
        variance2 = sum2_sq - (sum2 * sum2) / weight_sum

        denominator = sqrt(max(zero(R), variance1) * max(zero(R), variance2))

        correlations[s, y, x] = denominator > 0 ? covariance / denominator : -R(Inf)
    else
        correlations[s, y, x] = covariance / weight_sum
    end

    return
end


function gpu_local_correlations!(
    correlations,
    image1,
    image2,
    weights,
    params::SolarLCT.LCTParameters
)

    Ny, Nx = size(image1)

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

    normalized = params.correlation == :normalized

    nshift = 2 * params.search_radius + 1
    total = nshift * nshift * Ny * Nx

    threads = 256
    blocks = cld(total, threads)

    CUDA.@cuda threads=threads blocks=blocks local_correlation_kernel!(
        correlations,
        image1,
        image2,
        weights,
        Nx,
        Ny,
        radius_x,
        radius_y,
        params.search_radius,
        boundary,
        normalized
    )

    return correlations

end