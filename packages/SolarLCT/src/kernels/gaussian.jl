function gaussian_kernel(params::LCTParameters{T}) where {T<:AbstractFloat}
    radius = window_radius(params)
    size = window_size(params)
    
    weights = Matrix{T}(undef, size, size)
    σ² = 2 * params.sigma^2

    for i in -radius:radius
        for j in -radius:radius
            weights[j + radius + 1, i + radius + 1] = exp(-(i^2 + j^2) / σ²)
        end
    end

    weights ./= sum(weights)

    return weights
end