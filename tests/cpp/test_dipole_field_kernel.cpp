#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <libewald/kernels/dipole_field.hpp>
#include <libewald/kernels/quadrupole_quadrupole.hpp>

TEST_CASE("Dipole field gradient is the derivative of the dipole field", "[dipole_field]")
{
    constexpr double                     alpha = 0.73;
    constexpr double                     step  = 1.0e-5;
    const libewald::DipoleFieldKernel<0> field_kernel(alpha);
    const libewald::DipoleFieldKernel<1> gradient_kernel(alpha);

    libewald::Tensor<double, 3> displacement;
    displacement(0) = 0.4;
    displacement(1) = -0.7;
    displacement(2) = 1.1;

    const auto gradient = gradient_kernel.real_space(displacement);
    for (std::size_t derivative_axis = 0; derivative_axis < 3; ++derivative_axis)
    {
        auto plus  = displacement;
        auto minus = displacement;
        plus(derivative_axis) += step;
        minus(derivative_axis) -= step;
        const auto field_plus  = field_kernel.real_space(plus);
        const auto field_minus = field_kernel.real_space(minus);

        for (std::size_t field_axis = 0; field_axis < 3; ++field_axis)
        {
            for (std::size_t source_axis = 0; source_axis < 3; ++source_axis)
            {
                const double finite_difference =
                    (field_plus(field_axis, source_axis) - field_minus(field_axis, source_axis)) /
                    (2.0 * step);
                REQUIRE(gradient(field_axis, derivative_axis, source_axis) ==
                        Catch::Approx(finite_difference).margin(2.0e-9));
            }
        }
    }
}

TEST_CASE("Dipole field gradient has the expected imaginary reciprocal operator", "[dipole_field]")
{
    const libewald::DipoleFieldKernel<0> field_kernel(0.81);
    const libewald::DipoleFieldKernel<1> gradient_kernel(0.81);

    libewald::Tensor<double, 3> wavevector;
    wavevector(0) = 0.3;
    wavevector(1) = -0.8;
    wavevector(2) = 1.2;

    const auto field_operator    = field_kernel.reciprocal_space(wavevector);
    const auto gradient_operator = gradient_kernel.reciprocal_space(wavevector);
    for (std::size_t field_axis = 0; field_axis < 3; ++field_axis)
    {
        for (std::size_t derivative_axis = 0; derivative_axis < 3; ++derivative_axis)
        {
            for (std::size_t source_axis = 0; source_axis < 3; ++source_axis)
            {
                REQUIRE(gradient_operator.real(field_axis, derivative_axis, source_axis) == 0.0);
                REQUIRE(gradient_operator.imaginary(field_axis, derivative_axis, source_axis) ==
                        Catch::Approx(field_operator(field_axis, source_axis) *
                                      wavevector(derivative_axis)));
            }
        }
    }

    const auto self = gradient_kernel.self();
    for (std::size_t component = 0; component < self.size; ++component)
    {
        REQUIRE(self.data()[component] == 0.0);
    }
    const auto zero_mode = gradient_kernel.zero_mode({});
    REQUIRE(zero_mode.data()[0] == 0.0);
}

TEST_CASE("Second dipole field derivative agrees with the fourth derivative kernel",
          "[dipole_field]")
{
    constexpr double                           alpha = 0.67;
    const libewald::DipoleFieldKernel<2>       dipole_derivative(alpha);
    const libewald::QuadrupoleQuadrupoleKernel fourth_derivative(alpha);

    libewald::Tensor<double, 3> displacement;
    displacement(0)            = -0.6;
    displacement(1)            = 0.9;
    displacement(2)            = 1.3;
    const auto dipole_real     = dipole_derivative.real_space(displacement);
    const auto quadrupole_real = fourth_derivative.real_space(displacement);
    const auto dipole_self     = dipole_derivative.self();
    const auto quadrupole_self = fourth_derivative.self();

    for (std::size_t component = 0; component < dipole_real.size; ++component)
    {
        REQUIRE(dipole_real.data()[component] ==
                Catch::Approx(quadrupole_real.data()[component]).epsilon(2.0e-13));
        REQUIRE(dipole_self.data()[component] ==
                Catch::Approx(quadrupole_self.data()[component]).epsilon(2.0e-13));
    }
}
