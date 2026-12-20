module SolarAnalysis

include("types.jl")
include("parameters.jl")
include("gamma_detection/offsets.jl")
include("gamma_detection/components.jl")
include("gamma_detection/gamma.jl")

export GammaParameters
export label_components
export compute_gamma

end
