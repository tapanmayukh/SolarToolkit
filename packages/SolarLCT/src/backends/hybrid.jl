function partition_columns(
    image_width::Int,
    cpu_fraction::Float64
)
    0 < cpu_fraction < 1 || throw(ArgumentError("cpu_fraction must be in the range (0, 1)"))

    image_width >= 2 || throw(ArgumentError("Hybrid execution requires at least two columns"))

    n_cpu = clamp(
        round(Int, image_width * cpu_fraction),
        1, image_width - 1
    )

    cpu_columns = 1:n_cpu
    gpu_columns = (n_cpu + 1):image_width

    return cpu_columns, gpu_columns

end