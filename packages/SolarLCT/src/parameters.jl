struct LCTParameters{T<:AbstractFloat}
    sigma::T
    truncate::T
    search_radius::Int

    pixel_scale::T    # km/pixel
    cadence::T        # seconds

    subpixel::Bool

    boundary::Symbol
    correlation::Symbol
end


Base.@kwdef struct ExecutionConfig
    backend::Symbol = :cpu
    threaded::Bool = true
end


function LCTParameters(;
    sigma::Real = 3.0,
    truncate::Union{Nothing, Real} = nothing,
    search_radius::Integer = 5,
    pixel_scale::Union{Nothing, Real} = nothing,
    cadence::Union{Nothing, Real} = nothing,
    subpixel::Bool = true,
    boundary::Symbol = :truncate,
    correlation::Symbol = :covariance
)
    σ = float(sigma)
    τ = truncate === nothing ? oftype(σ, 3) : float(truncate)
    p = pixel_scale === nothing ? oftype(σ, 10) : float(pixel_scale)
    c = cadence === nothing ? oftype(σ, 1) : float(cadence)

    T = promote_type(typeof(σ), typeof(τ), typeof(p), typeof(c))

    return LCTParameters{T}(
        T(σ), T(τ), Int(search_radius), T(p), T(c), subpixel, boundary, correlation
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
        params.boundary,
        params.correlation
    )
    
end


function window_radius(params::LCTParameters)
    return ceil(Int, params.sigma * params.truncate)
end

function window_size(params::LCTParameters)
    return 2 * window_radius(params) + 1
end


function validate_parameters(params::LCTParameters)

    params.sigma > 0 ||
        throw(ArgumentError("sigma must be positive"))

    params.truncate > 0 ||
        throw(ArgumentError("truncate must be positive"))

    params.search_radius >= 1 ||
        throw(ArgumentError("search_radius must be at least 1"))

    params.pixel_scale > 0 ||
        throw(ArgumentError("pixel_scale must be positive"))

    params.cadence > 0 ||
        throw(ArgumentError("cadence must be positive"))

    params.boundary in (:truncate, :nan, :reflect) ||
        throw(ArgumentError("Unsupported boundary mode"))

    params.correlation in (:covariance, :normalized) ||
        throw(ArgumentError("Unsupported correlation mode"))

    return nothing
end
