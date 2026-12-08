@inline function reflect_index(i::Int, n::Int)
    n == 1 && return 1

    period = 2 * n - 2
    k = mod(i - 1, period)

    return k < n ? k + 1 : period - k + 1
end

function local_correlation(
    image1::AbstractMatrix{T},
    image2::AbstractMatrix{T},
    weights::AbstractMatrix,
    x::Int,
    y::Int,
    dx::Int,
    dy::Int;
    boundary::Symbol = :truncate,
    correlation::Symbol = :covariance
) where {T<:AbstractFloat}

    radius_y = size(weights, 1) ÷ 2
    radius_x = size(weights, 2) ÷ 2

    weight_sum = zero(T)
    sum1 = zero(T)
    sum2 = zero(T)

    for i in -radius_x:radius_x
        for j in -radius_y:radius_y
            
            x1, y1 = x + i, y + j
            x2, y2 = x1 + dx, y1 + dy

            if boundary == :reflect_index
                x1 = reflect_index(x1, size(image1, 2))
                y1 = reflect_index(y1, size(image1, 1))
                x2 = reflect_index(x2, size(image2, 2))
                y2 = reflect_index(y2, size(image2, 1))
            
            elseif boundary == :truncate
                if !checkbounds(Bool, image1, y1, x1) || !checkbounds(Bool, image2, y2, x2)
                    continue
                end
            end

            w = weights[j + radius_y + 1, i + radius_x + 1]
            weight_sum += w

            sum1 += w * image1[y1, x1]
            sum2 += w * image2[y2, x2]

        end
    end

    weight_sum > 0 || return -T(Inf)

    mean1 = sum1 / weight_sum
    mean2 = sum2 / weight_sum

    covariance = zero(T)
    variance1 = zero(T)
    variance2 = zero(T)

    for i in -radius_x:radius_x
        for j in -radius_y:radius_y
            
            x1, y1 = x + i, y + j
            x2, y2 = x1 + dx, y1 + dy

            if boundary == :reflect
                x1 = reflect_index(x1, size(image1, 2))
                y1 = reflect_index(y1, size(image1, 1))
                x2 = reflect_index(x2, size(image2, 2))
                y2 = reflect_index(y2, size(image2, 1))

            elseif boundary == :truncate
                if !checkbounds(Bool, image1, y1, x1) ||
                   !checkbounds(Bool, image2, y2, x2)
                    continue
                end
            end

            w = weights[j + radius_y + 1, i + radius_x + 1]

            a = image1[y1, x1] - mean1
            b = image2[y2, x2] - mean2
            
            covariance += w * a * b
            variance1 += w * a^2
            variance2 += w * b^2
        end
    end

    if correlation == :covariance
        return covariance / weight_sum
    
    elseif correlation == :normalized
        
        denominator = sqrt(variance1 * variance2)
        denominator > 0 || return -T(Inf)

        return covariance / denominator
    
    else
        throw(ArgumentError("Unsupported correlation mode: $correlation"))
    end

end