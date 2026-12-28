abstract type AbstractBackend end

struct CPUBackend <: AbstractBackend end
struct GPUBackend <: AbstractBackend end
struct HybridBackend <: AbstractBackend end

Base.@kwdef struct ExecutionConfig
    backend::AbstractBackend = CPUBackend()
    cpu_threaded::Bool = true
    cpu_fraction::Float64 = 0.5
    gpu_algorithm::Symbol = :two_stage
end

mutable struct LCTWorkspace{I, W, D, C, P}
    image1::I
    image2::I
    weights::W
    dx::D
    dy::D
    correlations::C
    parameters::P
end