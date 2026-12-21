struct VortexCandidate{T<:AbstractFloat}
    label::Int
    area::Int
    centroid::Ntuple{2, T}
    bbox::NTuple{4, Int}
    peak::T
    rotation::Int8
end