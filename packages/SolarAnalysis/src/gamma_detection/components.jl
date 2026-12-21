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

function component_properties(
    labels::AbstractMatrix{<:Integer},
    gamma1::AbstractMatrix{<:Real},
    gamma2::AbstractMatrix{<:Real},
    ncomponents::Int
)
    size(labels) == size(gamma1) == size(gamma2) || throw(DimensionMismatch("All arrays must have identical dimensions."))
    R = promote_type(float(eltype(gamma1)), float(eltype(gamma2)))

    areas = zeros(Int, ncomponents)
    sum_x = zeros(R, ncomponents)
    sum_y = zeros(R, ncomponents)

    xmin = fill(typemax(Int), ncomponents)
    xmax = fill(typemin(Int), ncomponents)
    ymin = fill(typemax(Int), ncomponents)
    ymax = fill(typemin(Int), ncomponents)

    peaks = zeros(R, ncomponents)
    peak_sign = zeros(Int8, ncomponents)

    for j in axes(labels, 2), i in axes(labels, 1)
        label = labels[i, j]
        label == 0 && continue

        areas[label] += 1
        sum_x[label] += j
        sum_y[label] += i

        xmin[label] = min(xmin[label], j)
        xmax[label] = max(xmax[label], j)
        ymin[label] = min(ymin[label], i)
        ymax[label] = max(ymax[label], i)

        value = abs(R(gamma2[i, j]))

        if isfinite(value) && value > peaks[label]
            peaks[label] = value
            peak_sign[label] = sign(gamma2[i, j])
        end
    end

    candidates = VortexCandidate{R}[]

    for k in 1:ncomponents
        areas[k] == 0 && continue

        centroid = (sum_x[k] / areas[k], sum_y[k] / areas[k])
        bbox = (xmin[k], xmax[k], ymin[k], ymax[k])

        push!(
            candidates,
            VortexCandidate{R}(
                k,
                areas[k],
                centroid,
                bbox,
                peaks[k],
                peak_sign[k]
            )
        )

    end

    return candidates
end
