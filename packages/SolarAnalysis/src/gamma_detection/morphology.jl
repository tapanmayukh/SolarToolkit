function morphological_closing(
    mask::AbstractMatrix{Bool};
    radius::Int = 1,
)
    radius >= 0 || throw(ArgumentError("Radius must be non-negative."))
    radius == 0 && return copy(mask)

    offsets = create_neighbourhood(radius, Float64)
    offsets = Tuple((dx, dy) for (dx, dy, _) in offsets)

    m, n = size(mask)

    dilated = falses(m, n)

    for j in 1:n, i in 1:m
        for (dx, dy) in offsets
            ni = i + dy
            nj = j + dx

            if checkbounds(Bool, mask, ni, nj) && mask[ni, nj]
                dilated[i, j] = true
                break
            end
        end
    end

    closed = falses(m, n)

    for j in 1:n, i in 1:m
        all_set = true

        for (dx, dy) in offsets
            ni = i + dy
            nj = j + dx

            if !checkbounds(Bool, dilated, ni, nj) || !dilated[ni, nj]
                all_set = false
                break
            end
        end

        closed[i, j] = all_set
    end
    
    return closed
end