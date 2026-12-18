function process_lct(
    frames::AbstractArray{T, 3},
    params::LCTParameters = LCTParameters();
    start_time::Real = 0.0,
    execution::ExecutionConfig = ExecutionConfig()
) where {T<:AbstractFloat}

    nframes = size(frames, 3)

    nframes >= 2 || throw(ArgumentError("At least two frames are required."))
    isfinite(start_time) || throw(ArgumentError("Start time must be finite."))
    isfinite(params.cadence) && params.cadence > 0 || throw(ArgumentError("Cadence must be finite and positive."))

    times = Float64(start_time) .+ (0:nframes - 1) .* Float64(params.cadence)

    return process_lct_pairs(frames, times, params; execution = execution)
end


function process_lct(
    frames::AbstractArray{T, 3},
    times::AbstractVector{<:Real},
    params::LCTParameters = LCTParameters();
    execution::ExecutionConfig = ExecutionConfig()
) where {T<:AbstractFloat}

    return process_lct_pairs(frames, times, params; execution = execution)
end


function process_lct_pairs(
    frames::AbstractArray{T, 3},
    times::AbstractVector{<:Real},
    params::LCTParameters = LCTParameters();
    execution::ExecutionConfig = ExecutionConfig()
) where {T<:AbstractFloat}

    nframes = size(frames, 3)
    validate_times(times, nframes)

    height, width, _ = size(frames)
    nvelocity = nframes - 1

    R = promote_type(T, typeof(params.sigma))

    vx = Array{R, 3}(undef, height, width, nvelocity)
    vy = Array{R, 3}(undef, height, width, nvelocity)

    midpoint_times = Vector{Float64}(undef, nvelocity)

    workspace = if execution.backend isa GPUBackend
        SolarLCT.create_workspace(
            @view(frames[:, :, 1]),
            params,
            execution
        )
    else
        nothing
    end

    for i in 1:nvelocity
        image1 = @view frames[:, :, i]
        image2 = @view frames[:, :, i + 1]

        dt = times[i + 1] - times[i]

        vx_i, vy_i = if workspace === nothing
            lct(
                image1,
                image2,
                params;
                dt = dt,
                execution = execution
            )
        else
            SolarLCT.execute_lct!(
                execution.backend,
                workspace,
                image1,
                image2,
                params,
                execution,
                dt
            )
        end

        vx[:, :, i] .= vx_i
        vy[:, :, i] .= vy_i

        midpoint_times[i] = (Float64(times[i]) + Float64(times[i + 1])) / 2
    end

    return LCTSeries(vx, vy, midpoint_times)

end