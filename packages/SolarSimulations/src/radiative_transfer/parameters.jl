Base.@kwdef struct RadiativeTransferParameters{T<:AbstractFloat}
    
    wavelength::T = T(504.931040e-9)
    convention::Symbol = :muram

end


Base.@kwdef struct ExecutionConfig

    backend::Symbol = :cpu
    threaded::Bool = true

end


function validate_parameters(params::RadiativeTransferParameters)

    params.wavelength > 0 || throw(ArgumentError("wavelength must be positive"))

    params.convention in (:muram,) || throw(ArgumentError("Unsupported radiative-transfer convention"))

    return nothing
end


function validate_execution(execution::ExecutionConfig)

    execution.backend in (:cpu,) || throw(ArgumentError("Only the CPU backend is currently implemented"))

    return nothing
end
