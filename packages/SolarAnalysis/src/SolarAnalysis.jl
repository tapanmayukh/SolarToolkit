module SolarAnalysis

using SolarObservations

include("derivatives/spatial.jl")


include("types.jl")
include("parameters.jl")
include("gamma_detection/offsets.jl")
include("gamma_detection/components.jl")
include("gamma_detection/gamma.jl")
include("gamma_detection/detection.jl")

export divergence
export vorticity

export GammaParameters
export label_components, component_properties
export compute_gamma
export detect_vortices

end
