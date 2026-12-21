function detect_vortices(
    vx::AbstractMatrix,
    vy::AbstractMatrix,
    params::GammaParameters;
    threshold::Real = 2 / π,
    min_swirl::Real = 0.0,
    dx::Real = params.pixel_scale,
    dy::Real = params.pixel_scale,
    closing_radius::Int = 0,
    min_area::Int = 1
)
    isfinite(threshold) && 0 <= threshold <= 1 || throw(ArgumentError("Threshold must be finite and between 0 and 1."))
    isfinite(min_swirl) && min_swirl >= 0 || throw(ArgumentError("Minimum swirling strength must be finite and non-negative."))
    closing_radius >= 0 || throw(ArgumentError("Closing radius must be non-negative"))
    min_area >= 1 || throw(ArgumentError("Minimum area must be at least 1"))

    gamma1, gamma2 = compute_gamma(vx, vy, params)

    lambda_ci = if min_swirl > 0.0
        swirling_strength(vx, vy, dx, dy)
    else
        nothing
    end

    mask = falses(size(gamma2))

    for j in axes(gamma2, 2), i in axes(gamma2, 1)
        valid = isfinite(gamma1[i, j]) && isfinite(gamma2[i, j]) && abs(gamma2[i, j]) > threshold

        if min_swirl > 0
            valid &= isfinite(lambda_ci[i, j]) && lambda_ci[i, j] > min_swirl
        end

        mask[i, j] = valid
    end

    if closing_radius > 0
        mask = morphological_closing(mask; radius=closing_radius)
    end

    labels, ncomponents = label_components(mask; connectivity=params.connectivity)
    candidates = component_properties(labels, gamma1, gamma2, ncomponents)

    filter!(candidate -> candidate.area >= min_area, candidates)

    return candidates
end