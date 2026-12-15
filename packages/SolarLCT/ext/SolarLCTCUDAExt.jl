module SolarLCTCUDAExt

using SolarLCT
using CUDA

import SolarLCT: execute_lct

include("gpu.jl")

end