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