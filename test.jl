using SolarAnalysis

# Grid
ny, nx, nt = 32, 40, 3
dx, dy = 0.027, 0.027  # Mm
Ω = 0.5               # s⁻¹

# Coordinates (y increases with row index)
x = (0:nx-1) .* dx
y = (0:ny-1) .* dy

vx = Array{Float64}(undef, ny, nx, nt)
vy = similar(vx)

for t in 1:nt, j in 1:nx, i in 1:ny
    vx[i, j, t] = -Ω * y[i]
    vy[i, j, t] =  Ω * x[j]
end

# Calculate diagnostics
div = divergence(vx, vy, dx, dy)
ω = vorticity(vx, vy, dx, dy)

# Expected results
@assert all(isapprox.(div, 0.0; atol=1e-12))
@assert all(isapprox.(ω, 2Ω; atol=1e-12))

println("Maximum absolute divergence: ", maximum(abs, div))
println("Maximum vorticity error: ", maximum(abs, ω .- 2Ω))
println("Spatial derivative validation passed.")