function spatial_derivative(
    field::AbstractArray{T, 3},
    spacing::Real,
    dim::Int
) where {T<:AbstractFloat}

    isfinite(spacing) && spacing > 0 || throw(ArgumentError("Spacing must be finite and positive."))
    dim in (1, 2) || throw(ArgumentError("Spatial dimension must be 1 or 2."))

    n = size(field, dim)
    n >= 3 || throw(ArgumentError("At least three grid points are required."))

    R = promote_type(T, typeof(float(spacing)))
    derivative = Array{R, 3}(undef, size(field))

    h = R(spacing)
    scale = inv(2 * h)

    if dim == 1
        @views begin
            derivative[2:end-1, :, :] .= (field[3:end, :, :] .- field[1:end-2, :, :]) .* scale
            derivative[1, :, :] .= (-3 .* field[1, :, :] .+ 4 .* field[2, :, :] .- field[3, :, :]) .* scale
            derivative[end, :, :] .= (3 .* field[end, :, :] .- 4 .* field[end-1, :, :] .+ field[end-2, :, :]) .* scale
        end
    else
        @views begin
            derivative[:, 2:end-1, :] .= (field[:, 3:end, :] .- field[:, 1:end-2, :]) .* scale
            derivative[:, 1, :] .= (-3 .* field[:, 1, :] .+ 4 .* field[:, 2, :] .- field[:, 3, :]) .* scale
            derivative[:, end, :] .= (3 .* field[:, end, :] .- 4 .* field[:, end-1, :] .+ field[:, end-2, :]) .* scale
        end
    end

    return derivative

end


function divergence(
    vx::AbstractArray{T, 3},
    vy::AbstractArray{S, 3},
    dx::Real,
    dy::Real
) where {T<:AbstractFloat, S<:AbstractFloat}

    size(vx) == size(vy) || throw(DimensionMismatch("Velocity components must have the same dimensions."))

    dvx_dx = spatial_derivative(vx, dx, 2)
    dvy_dy = spatial_derivative(vy, dy, 1)

    return dvx_dx .+ dvy_dy

end


function vorticity(
    vx::AbstractArray{T, 3},
    vy::AbstractArray{S, 3},
    dx::Real,
    dy::Real
) where {T<:AbstractFloat, S<:AbstractFloat}

    size(vx) == size(vy) || throw(DimensionMismatch("Velocity components must have the same dimensions."))

    dvy_dx = spatial_derivative(vy, dx, 2)
    dvx_dy = spatial_derivative(vx, dy, 1)

    return dvy_dx .- dvx_dy

end


function swirling_strength(
    vx::AbstractMatrix{<:Real},
    vy::AbstractMatrix{<:Real},
    dx::Real,
    dy::Real
)
    axes(vx) == axes(vy) || throw(DimensionMismatch("Velocity components must have identical dimensions."))
    isfinite(dx) && dx > 0 || throw(ArgumentError("dx must be finite and positive."))
    isfinite(dy) && dy > 0 || throw(ArgumentError("dy must be finite and positive."))

    R = promote_type(float(eltype(vx)), float(eltype(vy)), typeof(float(dx)), typeof(float(dy)))

    lambda_ci = fill(R(NaN), size(vx))

    for j in (firstindex(vx, 2) + 1):(lastindex(vx, 2) - 1)
        for i in (firstindex(vx, 1) + 1):(lastindex(vx, 1) - 1)
            dvx_dx = (vx[i, j + 1] - vx[i, j - 1]) / (2 * dx)
            dvy_dy = (vy[i + 1, j] - vy[i - 1, j]) / (2 * dy)
            dvx_dy = (vx[i + 1, j] - vx[i - 1, j]) / (2 * dy)
            dvy_dx = (vy[i, j + 1] - vy[i, j - 1]) / (2 * dx)

            all(isfinite, (dvx_dx, dvy_dy, dvx_dy, dvy_dx)) || continue

            trace = dvx_dx + dvy_dy
            determinant = dvx_dx * dvy_dy - dvx_dy * dvy_dx

            discriminant = determinant - (trace^2) / 4

            if discriminant > 0
                lambda_ci[i, j] = sqrt(discriminant)
            else
                lambda_ci[i, j] = zero(R)
            end
        end
    end

    return lambda_ci
end