struct GammaParameters{T<:AbstractFloat}
    radius::Int
    pixel_scale::T
    boundary::Symbol
    connectivity::Symbol

    function GammaParameters(;
        radius::Int = 5,
        pixel_scale::T = 10.0,
        boundary::Symbol = :truncate,
        connectivity::Symbol = :eight
    ) where {T<:AbstractFloat}

        radius > 0 || throw(ArgumentError("Radius must be positive"))
        isfinite(pixel_scale) && pixel_scale > 0 || throw(ArgumentError("Pixel scale must be finite and positive"))
        boundary in (:truncate, :nan) || throw(ArgumentError("Unsupported boundary mode: $boundary"))
        connectivity in (:four, :eight) || throw(ArgumentError("Unsupported connectivity: $connectivity"))

        new{T}(radius, pixel_scale, boundary, connectivity)
    end
end