module SolarLCT

include("types.jl")
include("parameters.jl")

include("kernels/gaussian.jl")
include("kernels/correlation.jl")

include("algorithms/lct.jl")
include("interpolation/subpixel.jl")

export LCTParameters, ExecutionConfig

export window_radius, window_size, validate_parameters

export gaussian_kernel

export local_correlation

export find_displacement

export quadratic_peak

export lct

end