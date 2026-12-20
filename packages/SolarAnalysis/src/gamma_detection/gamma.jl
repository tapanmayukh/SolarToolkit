@inline function _compute_gamma_pixel!(
    gamma1, gamma2, vx, vy, i, j, offsets,
    ::Val{true},
    ::Type{R}
) where {R<:AbstractFloat}

    vxp = R(@inbounds vx[i, j])
    vyp = R(@inbounds vy[i, j])
    valid_center = isfinite(vxp) && isfinite(vyp)

    sum1 = zero(R)
    sum2 = zero(R)
    n1 = 0
    n2 = 0

    @inbounds for (dx, dy, inv_distance) in offsets

        x = j + dx
        y = i + dy

        vxm = R(@inbounds vx[y, x])
        vym = R(@inbounds vy[y, x])

        isfinite(vxm) && isfinite(vym) || continue
        
        speed = hypot(vxm, vym)

        if speed > 0
            cross1 = dx * vym - dy * vxm
            sum1 += cross1 * inv_distance / speed
        end

        n1 += 1

        if valid_center
            dvx = vxm - vxp
            dvy = vym - vyp

            dv = hypot(dvx, dvy)

            if dv > 0
                cross2 = dx * dvy - dy * dvx
                sum2 += cross2 * inv_distance / dv
            end

            n2 += 1
        end
    end

    if n1 > 0
        @inbounds gamma1[i, j] = sum1 / n1
    end

    if n2 > 0
        @inbounds gamma2[i, j] = sum2 / n2
    end

    return nothing

end


@inline function _compute_gamma_pixel!(
    gamma1, gamma2, vx, vy, i, j, offsets,
    ::Val{false},
    ::Type{R}
) where {R<:AbstractFloat}

    vxp = R(vx[i, j])
    vyp = R(vy[i, j])
    valid_center = isfinite(vxp) && isfinite(vyp)

    sum1 = zero(R)
    sum2 = zero(R)
    n1 = 0
    n2 = 0

    for (dx, dy, inv_distance) in offsets

        x = j + dx
        y = i + dy

        checkbounds(Bool, vx, x, y) || continue

        vxm = R(vx[y, x])
        vym = R(vy[y, x])

        isfinite(vxm) && isfinite(vym) || continue
        
        speed = hypot(vxm, vym)

        if speed > 0
            cross1 = dx * vym - dy * vxm
            sum1 += cross1 * inv_distance / speed
        end

        n1 += 1

        if valid_center
            dvx = vxm - vxp
            dvy = vym - vyp

            dv = hypot(dvx, dvy)

            if dv > 0
                cross2 = dx * dvy - dy * dvx
                sum2 += cross2 * inv_distance / dv
            end

            n2 += 1
        end
    end

    if n1 > 0
        gamma1[i, j] = sum1 / n1
    end

    if n2 > 0
        gamma2[i, j] = sum2 / n2
    end

    return nothing
end


function compute_gamma(
    vx::AbstractMatrix{<:Real},
    vy::AbstractMatrix{<:Real},
    params::GammaParameters
)

    axes(vx) == axes(vy) || throw(DimensionMismatch("vx and vy must have the same dimensions"))

    R = promote_type(float(eltype(vx)), float(eltype(vy)))

    gamma1 = similar(vx, R)
    gamma2 = similar(vx, R)

    fill!(gamma1, R(NaN))
    fill!(gamma2, R(NaN))
    
    r = params.radius
    offsets = create_neighbourhood(r, R)

    ilo = first(axes(vx, 1)) + r
    ihi = last(axes(vx, 1)) - r
    jlo = first(axes(vx, 2)) + r
    jhi = last(axes(vx, 2)) - r

    Threads.@threads for j in axes(vx, 2)
        for i in axes(vx, 1)

            interior = (ilo <= i <= ihi) && (jlo <= j <= jhi)
            if interior
                _compute_gamma_pixel!(gamma1, gamma2, vx, vy, i, j, offsets, Val(true), R)
            elseif params.boundary == :truncate
                _compute_gamma_pixel!(gamma1, gamma2, vx, vy, i, j, offsets, Val(false), R)
            end
        end
    end

    return gamma1, gamma2
end