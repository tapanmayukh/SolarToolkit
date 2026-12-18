module SolarObservations

using SolarLCT

include("types/lct_series.jl")
include("validation/time_series.jl")
include("processing/lct_series.jl")

export LCTSeries
export process_lct

end
