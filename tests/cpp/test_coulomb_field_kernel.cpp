#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <numbers>

#include "../common/kernel_value.hpp"

TEST_CASE("Coulomb field gradient is the derivative of the Coulomb field", "[coulomb_field]")
{
    constexpr double                               alpha = 0.73;
    constexpr double                               step  = 1.0e-5;
    const libewald::CartesianMultipoleKernel<0, 1> field_kernel(alpha);
    const libewald::CartesianMultipoleKernel<0, 2> gradient_kernel(alpha);

    libewald::Tensor<double, 3> displacement;
    displacement(0) = 0.4;
    displacement(1) = -0.7;
    displacement(2) = 1.1;

    const auto gradient = kernel_test::real_space(gradient_kernel, displacement);
    for (std::size_t derivative_axis = 0; derivative_axis < 3; ++derivative_axis)
    {
        auto plus  = displacement;
        auto minus = displacement;
        plus(derivative_axis) += step;
        minus(derivative_axis) -= step;
        const auto field_plus  = kernel_test::real_space(field_kernel, plus);
        const auto field_minus = kernel_test::real_space(field_kernel, minus);

        for (std::size_t field_axis = 0; field_axis < 3; ++field_axis)
        {
            const double finite_difference =
                (field_plus(field_axis) - field_minus(field_axis)) / (2.0 * step);
            REQUIRE(gradient(field_axis, derivative_axis) ==
                    Catch::Approx(finite_difference).margin(2.0e-9));
        }
    }
}

TEST_CASE("Coulomb field has the expected reciprocal operators", "[coulomb_field]")
{
    const libewald::CartesianMultipoleKernel<0, 1> field_kernel(0.81);
    const libewald::CartesianMultipoleKernel<0, 2> gradient_kernel(0.81);

    libewald::Tensor<double, 3> wavevector;
    wavevector(0) = 0.3;
    wavevector(1) = -0.8;
    wavevector(2) = 1.2;

    const auto field_operator    = kernel_test::reciprocal_space(field_kernel, wavevector);
    const auto gradient_operator = kernel_test::reciprocal_space(gradient_kernel, wavevector);
    for (std::size_t field_axis = 0; field_axis < 3; ++field_axis)
    {
        for (std::size_t derivative_axis = 0; derivative_axis < 3; ++derivative_axis)
        {
            REQUIRE(
                gradient_operator(field_axis, derivative_axis) ==
                Catch::Approx(-field_operator.imaginary(field_axis) * wavevector(derivative_axis)));
        }
    }

    const auto self = kernel_test::self(gradient_kernel);
    REQUIRE(self(0, 0) != 0.0);
    REQUIRE(self(0, 1) == 0.0);
    const auto zero_mode = kernel_test::zero_mode(gradient_kernel, {});
    REQUIRE(zero_mode.data()[0] == 0.0);
}

TEST_CASE("Coulomb field approaches the bare potential gradient", "[coulomb_field]")
{
    const libewald::CartesianMultipoleKernel<0, 1>            kernel(1.0e-8);
    libewald::CartesianMultipoleKernel<0, 1>::coordinate_type displacement;
    displacement(0)  = 2.0;
    const auto field = kernel_test::real_space(kernel, displacement);
    REQUIRE(field(0) == Catch::Approx(-0.25).margin(1.0e-12));
    REQUIRE(field(1) == 0.0);
    REQUIRE(field(2) == 0.0);
}

TEST_CASE("Coulomb field zero mode is a uniform boundary field", "[coulomb_field]")
{
    const libewald::CartesianMultipoleKernel<0, 1>                   kernel(0.8);
    libewald::CartesianMultipoleKernel<0, 1>::zero_mode_context_type context;
    context.total_dipole(0)       = 1.0;
    context.total_dipole(1)       = -2.0;
    context.volume                = 7.0;
    context.external_permittivity = 1.0;

    const auto   field     = kernel_test::zero_mode(kernel, context);
    const double prefactor = 4.0 * std::numbers::pi / (3.0 * context.volume);
    REQUIRE(field(0) == Catch::Approx(prefactor));
    REQUIRE(field(1) == Catch::Approx(-2.0 * prefactor));
}
