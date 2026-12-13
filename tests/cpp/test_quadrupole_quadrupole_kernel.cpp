#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <numbers>

#include "../common/kernel_value.hpp"

TEST_CASE("Quadrupole real-space kernel differentiates the dipole kernel twice",
          "[quadrupole_quadrupole_kernel]")
{
    constexpr double                               alpha = 0.7;
    constexpr double                               step  = 2.0e-4;
    const libewald::CartesianMultipoleKernel<1, 1> dipole_kernel(
        alpha, {.source_convention = libewald::MultipoleKernelConvention::raw_derivative});
    const libewald::CartesianMultipoleKernel<2, 2> quadrupole_kernel(
        alpha, {.source_convention = libewald::MultipoleKernelConvention::raw_derivative});

    libewald::Tensor<double, 3> displacement;
    displacement(0) = 0.8;
    displacement(1) = -0.5;
    displacement(2) = 1.1;

    // A mixed centered difference avoids cancellation from applying a second
    // difference twice along the same coordinate.
    auto shifted = [&](double y_shift, double z_shift)
    {
        auto value = displacement;
        value(1) += y_shift;
        value(2) += z_shift;
        return kernel_test::real_space(dipole_kernel, value);
    };
    const auto plus_plus   = shifted(step, step);
    const auto plus_minus  = shifted(step, -step);
    const auto minus_plus  = shifted(-step, step);
    const auto minus_minus = shifted(-step, -step);
    const auto quadrupole  = kernel_test::real_space(quadrupole_kernel, displacement);

    for (std::size_t i = 0; i < 3; ++i)
    {
        for (std::size_t k = 0; k < 3; ++k)
        {
            const double finite_difference =
                (plus_plus(i, k) - plus_minus(i, k) - minus_plus(i, k) + minus_minus(i, k)) /
                (4.0 * step * step);
            REQUIRE(quadrupole(i, 1, k, 2) == Catch::Approx(finite_difference).margin(2.0e-7));
        }
    }
}

TEST_CASE("Quadrupole reciprocal kernel is the differentiated dipole kernel",
          "[quadrupole_quadrupole_kernel]")
{
    constexpr double                               alpha = 0.9;
    const libewald::CartesianMultipoleKernel<1, 1> dipole_kernel(
        alpha, {.source_convention = libewald::MultipoleKernelConvention::raw_derivative});
    const libewald::CartesianMultipoleKernel<2, 2> quadrupole_kernel(
        alpha, {.source_convention = libewald::MultipoleKernelConvention::raw_derivative});
    libewald::Tensor<double, 3> wavevector;
    wavevector(0) = 0.4;
    wavevector(1) = -0.7;
    wavevector(2) = 1.2;

    const auto dipole     = kernel_test::reciprocal_space(dipole_kernel, wavevector);
    const auto quadrupole = kernel_test::reciprocal_space(quadrupole_kernel, wavevector);
    for (std::size_t i = 0; i < 3; ++i)
    {
        for (std::size_t j = 0; j < 3; ++j)
        {
            for (std::size_t k = 0; k < 3; ++k)
            {
                for (std::size_t l = 0; l < 3; ++l)
                {
                    REQUIRE(quadrupole(i, j, k, l) ==
                            Catch::Approx(-wavevector(j) * wavevector(l) * dipole(i, k)));
                }
            }
        }
    }
}

TEST_CASE("Quadrupole self operator and zero mode use the fourth derivative limit",
          "[quadrupole_quadrupole_kernel]")
{
    constexpr double                               alpha = 0.8;
    const libewald::CartesianMultipoleKernel<2, 2> kernel(
        alpha, {.source_convention = libewald::MultipoleKernelConvention::raw_derivative});
    const auto   self        = kernel_test::self(kernel);
    const double coefficient = 8.0 * std::pow(alpha, 5) * std::numbers::inv_sqrtpi / 5.0;

    REQUIRE(self(0, 0, 0, 0) == Catch::Approx(3.0 * coefficient));
    REQUIRE(self(0, 0, 1, 1) == Catch::Approx(coefficient));
    REQUIRE(self(0, 1, 1, 0) == Catch::Approx(coefficient));
    REQUIRE(self(0, 0, 0, 1) == 0.0);

    const auto zero = kernel_test::zero_mode(kernel, {});
    for (std::size_t component = 0; component < zero.size; ++component)
    {
        REQUIRE(zero.data()[component] == 0.0);
    }
}
