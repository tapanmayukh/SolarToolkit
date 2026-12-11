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

    R = T

    radius_y = size(weights, 1) ÷ 2
    radius_x = size(weights, 2) ÷ 2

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

            w = R(weights[j + radius_y + 1, i + radius_x + 1])
            a = R(image1[y1, x1])
            b = R(image2[y2, x2])

            weight_sum += w
            sum1 += w * a
            sum2 += w * b
            sum1_sq += w * a^2
            sum2_sq += w * b^2
            sum12 += w * a * b

        end
    end

    weight_sum > 0 || return -R(Inf)

    covariance = sum12 - (sum1 * sum2) / weight_sum

    if correlation == :covariance
        return covariance / weight_sum
    
    elseif correlation == :normalized

        variance1 = sum1_sq - (sum1^2) / weight_sum
        variance2 = sum2_sq - (sum2^2) / weight_sum
        
        denominator = sqrt(max(zero(R), variance1) * max(zero(R), variance2))

        denominator > 0 || return -R(Inf)

        return covariance / denominator
    
    else
        throw(ArgumentError("Unsupported correlation mode: $correlation"))
    end

end