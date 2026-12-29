using Test
using SolarLCT

for sigma in (0.5, 0.75, 1.0, 1.5, 2.0)

    gaussian_values = ntuple(16) do k
        i = (k - 1) % 4
        j = (k - 1) ÷ 4

        dx = i - 1
        dy = j - 1

        exp(-((dx - 0.2)^2 + (dy + 0.3)^2) / (2sigma^2))
    end

    quadratic_values = (
        gaussian_values[1], gaussian_values[2], gaussian_values[3],
        gaussian_values[5], gaussian_values[6], gaussian_values[7],
        gaussian_values[9], gaussian_values[10], gaussian_values[11]
    )

    quadratic_result = subpixel_peak(Val(:quadratic), quadratic_values)
    bicubic_result = bicubic_peak(Val(:bicubic), gaussian_values)

    println("\nSigma: ", sigma)
    println("Quadratic: ", quadratic_result)
    println("Bicubic:   ", bicubic_result)
end