module SolarLCTCUDAExt

using SolarLCT
using CUDA

import SolarLCT: execute_lct, execute_lct!, create_workspace

include("gpu.jl")

end