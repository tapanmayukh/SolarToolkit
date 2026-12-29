struct LCTParameters{T<:AbstractFloat}
    sigma::T
    truncate::T
    search_radius::Int

    pixel_scale::T    # km/pixel
    cadence::T        # seconds

    subpixel::Bool
    subpixel_method::Symbol

    boundary::Symbol
end


function LCTParameters(;
    sigma::Real = 3.0,
    truncate::Union{Nothing, Real} = nothing,
    search_radius::Integer = 5,
    pixel_scale::Union{Nothing, Real} = nothing,
    cadence::Union{Nothing, Real} = nothing,
    subpixel::Bool = true,
    subpixel_method::Symbol = :quadratic,
    boundary::Symbol = :truncate
)
    sigma_value = float(sigma)
    truncate_value = truncate === nothing ? oftype(sigma_value, 3) : float(truncate)
    pixel_scale_value = pixel_scale === nothing ? oftype(sigma_value, 10) : float(pixel_scale)
    cadence_value = cadence === nothing ? oftype(sigma_value, 1) : float(cadence)

    T = promote_type(typeof(sigma_value), typeof(truncate_value), typeof(pixel_scale_value), typeof(cadence_value))

    return LCTParameters{T}(
        T(sigma_value), T(truncate_value), Int(search_radius), T(pixel_scale_value), T(cadence_value), subpixel, subpixel_method, boundary
    )
end


function convert_parameters(
    ::Type{T},
    params::LCTParameters
) where {T<:AbstractFloat}
    
    return LCTParameters{T}(
        T(params.sigma),
        T(params.truncate),
        params.search_radius,
        T(params.pixel_scale),
        T(params.cadence),
        params.subpixel,
        params.subpixel_method,
        params.boundary
    )
    
end


function window_radius(params::LCTParameters)
    return ceil(Int, params.sigma * params.truncate)
end

function window_size(params::LCTParameters)
    return 2 * window_radius(params) + 1
end


function validate_parameters(params::LCTParameters)

    params.sigma > 0 || throw(ArgumentError("sigma must be positive"))

    params.truncate > 0 || throw(ArgumentError("truncate must be positive"))

    params.search_radius >= 1 || throw(ArgumentError("search_radius must be at least 1"))

    params.pixel_scale > 0 || throw(ArgumentError("pixel_scale must be positive"))

    params.cadence > 0 || throw(ArgumentError("cadence must be positive"))

    params.subpixel_method in (:quadratic,) || throw(ArgumentError("Unsupported subpixel method"))

    params.boundary in (:truncate, :nan, :reflect) || throw(ArgumentError("Unsupported boundary mode"))

    return nothing
end

function validate_workspace_parameters(workspace_params::LCTParameters, params::LCTParameters)
    
    workspace_params.sigma == params.sigma || throw(ArgumentError("Workspace sigma does not match supplied parameters."))

    workspace_params.truncate == params.truncate || throw(ArgumentError("Workspace truncate does not match supplied parameters."))

    workspace_params.search_radius == params.search_radius || throw(ArgumentError("Workspace search_radius does not match supplied parameters."))

    return nothing
end