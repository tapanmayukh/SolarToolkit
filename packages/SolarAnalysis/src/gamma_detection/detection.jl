function detect_vortices(
    vx::AbstractMatrix,
    vy::AbstractMatrix,
    params::GammaParameters;
    threshold::Real = 2 / π
)
    isfinite(threshold) && 0 <= threshold <= 1 || throw(ArgumentError("Threshold must be finite and between 0 and 1."))

    gamma1, gamma2 = compute_gamma(vx, vy, params)

    mask = falses(size(gamma2))

    for j in axes(gamma2, 2), i in axes(gamma2, 1)
        mask[i, j] = isfinite(gamma1[i, j]) && isfinite(gamma2[i, j]) && abs(gamma2[i, j]) > threshold
    end

    labels, ncomponents = label_components(mask; connectivity = params.connectivity)

    return component_properties(labels, gamma1, gamma2, ncomponents)
end