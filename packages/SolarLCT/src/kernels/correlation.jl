@inline function reflect_index(index::Int, dimension::Int)
    dimension == 1 && return 1

    period = 2 * dimension
    wrapped_index = mod(index - 1, period)

    return wrapped_index < dimension ? wrapped_index + 1 : period - wrapped_index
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
    sum1_squared = zero(R)
    sum2_squared = zero(R)
    sum12 = zero(R)

    for offset_x in -radius_x:radius_x
        for offset_y in -radius_y:radius_y
            
            x1, y1 = x + offset_x, y + offset_y
            x2, y2 = x1 + dx, y1 + dy

            if boundary == :reflect
                x1 = reflect_index(x1, size(image1, 2))
                y1 = reflect_index(y1, size(image1, 1))
                x2 = reflect_index(x2, size(image2, 2))
                y2 = reflect_index(y2, size(image2, 1))
            
            elseif boundary == :truncate
                if !checkbounds(Bool, image1, y1, x1) || !checkbounds(Bool, image2, y2, x2)
                    continue
                end
            end

            weight = R(weights[offset_y + radius_y + 1, offset_x + radius_x + 1])
            value1 = R(image1[y1, x1])
            value2 = R(image2[y2, x2])

            weight_sum += weight
            sum1 += weight * value1
            sum2 += weight * value2
            sum1_squared += weight * value1^2
            sum2_squared += weight * value2^2
            sum12 += weight * value1 * value2

        end
    end

    weight_sum > 0 || return -R(Inf)

    covariance = sum12 - (sum1 * sum2) / weight_sum

    if correlation == :covariance
        return covariance / weight_sum
    
    elseif correlation == :normalized

        variance1 = sum1_squared - (sum1^2) / weight_sum
        variance2 = sum2_squared - (sum2^2) / weight_sum
        
        denominator = sqrt(max(zero(R), variance1) * max(zero(R), variance2))

        denominator > 0 || return -R(Inf)

        return covariance / denominator
    
    else
        throw(ArgumentError("Unsupported correlation mode: $correlation"))
    end

end