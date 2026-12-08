Base.@kwdef struct LCTParameters{T<:AbstractFloat}
    sigma::T = 3.0
    truncate::T = 3.0
    search_radius::Int = 5

    pixel_scale::T = 10.0   # km/pixel
    cadence::T = 1.0        # seconds

    subpixel::Bool = true

    boundary::Symbol = :truncate
    correlation::Symbol = :covariance
end

Base.@kwdef struct ExecutionConfig
    backend::Symbol = :cpu
    threaded::Bool = true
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
