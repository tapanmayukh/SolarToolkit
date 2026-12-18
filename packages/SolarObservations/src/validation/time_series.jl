function validate_times(times, nframes::Int)

    nframes >= 2 || throw(ArgumentError("At least two frames are required."))
    length(times) == nframes || throw(ArgumentError("Number of timestamps must match the number of frames."))

    all(isfinite, times) || throw(ArgumentError("All timestamps must be finite."))
    all(diff(times) .> 0) || throw(ArgumentError("Timestamps must be strictly increasing."))

    return nothing
end