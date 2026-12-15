module SolarLCT

include("types.jl")
include("parameters.jl")

include("kernels/gaussian.jl")
include("kernels/correlation.jl")

include("interpolation/subpixel.jl")

include("backends/cpu.jl")
include("backends/hybrid.jl")

include("algorithms/lct.jl")

export AbstractBackend, CPUBackend, GPUBackend, HybridBackend

export LCTParameters, ExecutionConfig
export lct

end