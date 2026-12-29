function subpixel_peak(::Val{:quadratic}, correlation_values::NTuple{9, T}) where {T<:AbstractFloat}

    center = correlation_values[5]

    coefficient_xx = (correlation_values[6] + correlation_values[4] - 2 * center) / 2
    coefficient_yy = (correlation_values[8] + correlation_values[2] - 2 * center) / 2
    coefficient_xy = (correlation_values[9] - correlation_values[7] - correlation_values[3] + correlation_values[1]) / 4
    coefficient_x  = (correlation_values[6] - correlation_values[4]) / 2
    coefficient_y  = (correlation_values[8] - correlation_values[2]) / 2

    hessian_xx = 2 * coefficient_xx
    hessian_yy = 2 * coefficient_yy
    determinant = hessian_xx * hessian_yy - coefficient_xy^2

    if hessian_xx >= 0 || determinant <= 0
        return zero(T), zero(T)
    end

    offset_x = (coefficient_xy * coefficient_y - hessian_yy * coefficient_x) / determinant
    offset_y = (coefficient_xy * coefficient_x - hessian_xx * coefficient_y) / determinant

    if abs(offset_x) > 1 || abs(offset_y) > 1
        return zero(T), zero(T)
    end

    return offset_x, offset_y
end