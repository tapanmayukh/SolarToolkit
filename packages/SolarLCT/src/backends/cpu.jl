function compute_column!(
    vx::Matrix{R},
    vy::Matrix{R},
    image1::AbstractMatrix,
    image2::AbstractMatrix,
    weights::AbstractMatrix{R},
    params::LCTParameters{R},
    x::Int,
    velocity_scale::R
) where {R<:AbstractFloat}

    for y in axes(image1, 1)

        dx, dy = find_displacement(
            image1, image2, weights,
            x, y, params.search_radius;
            subpixel = params.subpixel,
            subpixel_method = params.subpixel_method,
            boundary = params.boundary
        )

        vx[y, x] = dx * velocity_scale
        vy[y, x] = dy * velocity_scale

    end

    return nothing
end


function execute_lct(
    ::CPUBackend,
    image1::AbstractMatrix,
    image2::AbstractMatrix,
    weights::AbstractMatrix{R},
    params::LCTParameters{R},
    execution::ExecutionConfig,
    dt::R
) where {R<:AbstractFloat}

    image_height, image_width = size(image1)

    vx = Matrix{R}(undef, image_height, image_width)
    vy = Matrix{R}(undef, image_height, image_width)

    velocity_scale = params.pixel_scale / dt

    if execution.cpu_threaded
        Threads.@threads for x in 1:image_width
            compute_column!(vx, vy, image1, image2, weights, params, x, velocity_scale)
        end
    else
        for x in 1:image_width
            compute_column!(vx, vy, image1, image2, weights, params, x, velocity_scale)
        end
    end

    return vx, vy
end


function create_workspace(
    ::CPUBackend,
    image::AbstractMatrix{T},
    params::LCTParameters,
    execution::ExecutionConfig
) where {T<:AbstractFloat}

    validate_parameters(params)

    R = promote_type(T, typeof(params.sigma))
    work_params = convert_parameters(R, params)

    height, width = size(image)
    weights = gaussian_kernel(work_params)

    image1 = Matrix{R}(undef, height, width)
    image2 = Matrix{R}(undef, height, width)

    dx = Matrix{R}(undef, height, width)
    dy = Matrix{R}(undef, height, width)

    return LCTWorkspace(
        image1,
        image2,
        weights,
        dx,
        dy,
        nothing,
        work_params
    )
end


function execute_lct!(
    ::CPUBackend,
    workspace::LCTWorkspace,
    image1::AbstractMatrix{T},
    image2::AbstractMatrix{T},
    params::LCTParameters,
    execution::ExecutionConfig,
    dt::Real
) where {T<:AbstractFloat}

    size(image1) == size(image2) || throw(ArgumentError("Input images must have identical dimensions."))
    size(workspace.image1) == size(image1) || throw(DimensionMismatch("Workspace image dimensions do not match input image."))
    eltype(image1) == eltype(workspace.image1) || throw(ArgumentError("Input image element type does not match workspace element type."))
    isfinite(dt) && dt > 0 || throw(ArgumentError("Time difference must be finite and positive."))

    R = eltype(workspace.image1)
    work_params = convert_parameters(R, params)

    validate_workspace_parameters(workspace.parameters, work_params)

    copyto!(workspace.image1, image1)
    copyto!(workspace.image2, image2)

    velocity_scale = work_params.pixel_scale / R(dt)

    if execution.cpu_threaded
        Threads.@threads for x in axes(workspace.image1, 2)
            compute_column!(workspace.dx, workspace.dy, workspace.image1, workspace.image2, workspace.weights, work_params, x, velocity_scale)
        end
    else
        for x in axes(workspace.image1, 2)
            compute_column!(workspace.dx, workspace.dy, workspace.image1, workspace.image2, workspace.weights, work_params, x, velocity_scale)
        end
    end

    return workspace.dx, workspace.dy
end