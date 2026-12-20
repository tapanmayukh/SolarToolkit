function component_offsets(connectivity::Symbol)
    if connectivity == :four
        return [(-1, 0), (1, 0), (0, -1), (0, 1)]
    elseif connectivity == :eight
        return [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    else
        throw(ArgumentError("Unsupported connectivity: $connectivity"))
    end
end


function label_components(
    mask::AbstractMatrix{Bool};
    connectivity::Symbol = :eight
)
    offsets = component_offsets(connectivity)

    labels = zeros(Int, size(mask))
    queue = CartesianIndex{2}[]
    components = 0

    for j in axes(mask, 2), i in axes(mask, 1)
        mask[i, j] || continue
        labels[i, j] == 0 || continue

        components += 1
        empty!(queue)

        push!(queue, CartesianIndex(i, j))
        labels[i, j] = components

        head = 1
        while head <= length(queue)
            current = queue[head]
            head += 1

            for (di, dj) in offsets
                ni = current[1] + di
                nj = current[2] + dj

                checkbounds(Bool, mask, ni, nj) || continue
                mask[ni, nj] || continue
                labels[ni, nj] == 0 || continue

                labels[ni, nj] = components
                push!(queue, CartesianIndex(ni, nj))
            end
        end
    end

    return labels, components
end