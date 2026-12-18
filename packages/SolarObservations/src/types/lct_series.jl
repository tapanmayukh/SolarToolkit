struct LCTSeries{T<:AbstractFloat}
    vx::Array{T, 3}
    vy::Array{T, 3}
    times::Vector{Float64}
end