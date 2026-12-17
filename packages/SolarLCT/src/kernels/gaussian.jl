function gaussian_kernel(params::LCTParameters{T}) where {T<:AbstractFloat}
    radius = window_radius(params)
    window_size_px = window_size(params)
    
    weights = Matrix{T}(undef, window_size_px, window_size_px)
    two_sigma_squared = 2 * params.sigma^2

    for x in -radius:radius
        for y in -radius:radius
            weights[y + radius + 1, x + radius + 1] = exp(-(x^2 + y^2) / two_sigma_squared)
        end
    end

    weights ./= sum(weights)

    return weights
end