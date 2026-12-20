function create_neighbourhood(radius::Int, ::Type{T}) where {T<:AbstractFloat}
    r_squared = radius^2

    offsets = Tuple{Int, Int, T}[]

    for dx in -radius:radius, dy in -radius:radius
        dx^2 + dy^2 <= r_squared || continue
        dx == 0 && dy == 0 && continue

        inv_distance = inv(hypot(T(dx), T(dy)))

        push!(offsets, (dx, dy, inv_distance))
    end

    return offsets
end