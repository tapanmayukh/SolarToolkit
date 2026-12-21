module SolarAnalysis

using SolarObservations

include("derivatives/spatial.jl")


include("types.jl")
include("parameters.jl")
include("gamma_detection/offsets.jl")
include("gamma_detection/components.jl")
include("gamma_detection/gamma.jl")

export divergence
export vorticity

export GammaParameters
export label_components
export compute_gamma

end
