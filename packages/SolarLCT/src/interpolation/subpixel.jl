function quadratic_peak(C::NTuple{9, T}) where {T<:AbstractFloat}

    a = (C[6] + C[4] - 2 * C[5]) / 2
    b = (C[8] + C[2] - 2 * C[5]) / 2
    c = (C[9] - C[7] - C[3] + C[1]) / 4
    d = (C[6] - C[4]) / 2
    e = (C[8] - C[2]) / 2

    h11 = 2 * a
    h22 = 2 * b
    determinant = h11 * h22 - c^2

    if h11 >= 0 || determinant <= 0
        return zero(T), zero(T)
    end

    u = (c * e - h22 * d) / determinant
    v = (c * d - h11 * e) / determinant

    if abs(u) > 1 || abs(v) > 1
        return zero(T), zero(T)
    end

    return u, v

end