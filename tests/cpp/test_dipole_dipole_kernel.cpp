#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <limits>
#include <numbers>

#include "../common/kernel_value.hpp"

namespace
{

double screened_coulomb(const libewald::Tensor<double, 3>& point, double alpha)
{
    double radius_squared = 0.0;
    for (std::size_t axis = 0; axis < point.size; ++axis)
    {
        radius_squared += point(axis) * point(axis);
    }
    const double radius = std::sqrt(radius_squared);
    return std::erfc(alpha * radius) / radius;
}

double finite_difference_hessian(const libewald::Tensor<double, 3>& point,
                                 double                             alpha,
                                 std::size_t                        row,
                                 std::size_t                        column)
{
    constexpr double step = 1.0e-4;
    if (row == column)
    {
        auto plus  = point;
        auto minus = point;
        plus(row) += step;
        minus(row) -= step;
        return (screened_coulomb(plus, alpha) - 2.0 * screened_coulomb(point, alpha) +
                screened_coulomb(minus, alpha)) /
               (step * step);
    }

    auto plus_plus   = point;
    auto plus_minus  = point;
    auto minus_plus  = point;
    auto minus_minus = point;
    plus_plus(row) += step;
    plus_plus(column) += step;
    plus_minus(row) += step;
    plus_minus(column) -= step;
    minus_plus(row) -= step;
    minus_plus(column) += step;
    minus_minus(row) -= step;
    minus_minus(column) -= step;
    return (screened_coulomb(plus_plus, alpha) - screened_coulomb(plus_minus, alpha) -
            screened_coulomb(minus_plus, alpha) + screened_coulomb(minus_minus, alpha)) /
           (4.0 * step * step);
}

}  // namespace

TEST_CASE("Dipole real-space kernel approaches the negative bare Hessian", "[kernel][dipole]")
{
    const libewald::CartesianMultipoleKernel<1, 1>            kernel(1.0e-8);
    libewald::CartesianMultipoleKernel<1, 1>::coordinate_type displacement;
    displacement(0) = 2.0;

    const auto interaction = kernel_test::real_space(kernel, displacement);
    REQUIRE(interaction(0, 0) == Catch::Approx(-0.25).margin(1.0e-12));
    REQUIRE(interaction(1, 1) == Catch::Approx(0.125).margin(1.0e-12));
    REQUIRE(interaction(2, 2) == Catch::Approx(0.125).margin(1.0e-12));
    REQUIRE(interaction(0, 1) == 0.0);
}

TEST_CASE("Dipole real-space kernel is the negative Hessian of the screened Coulomb kernel",
          "[kernel][dipole]")
{
    const double                                              alpha = 0.7;
    const libewald::CartesianMultipoleKernel<1, 1>            kernel(alpha);
    libewald::CartesianMultipoleKernel<1, 1>::coordinate_type displacement;
    displacement(0) = 0.8;
    displacement(1) = -1.1;
    displacement(2) = 0.6;

    const auto interaction = kernel_test::real_space(kernel, displacement);
    for (std::size_t row = 0; row < displacement.size; ++row)
    {
        for (std::size_t column = 0; column < displacement.size; ++column)
        {
            const double numerical = finite_difference_hessian(displacement, alpha, row, column);
            REQUIRE(interaction(row, column) == Catch::Approx(-numerical).margin(2.0e-8));
        }
    }
}

TEST_CASE("Dipole reciprocal and self operators use the potential convention", "[kernel][dipole]")
{
    const double                                              alpha = 0.8;
    const libewald::CartesianMultipoleKernel<1, 1>            kernel(alpha);
    libewald::CartesianMultipoleKernel<1, 1>::coordinate_type wavevector;
    wavevector(0) = 1.0;
    wavevector(1) = 2.0;

    const double wavevector_squared = 5.0;
    const double prefactor          = 4.0 * std::numbers::pi *
                                      std::exp(-wavevector_squared / (4.0 * alpha * alpha)) /
                                      wavevector_squared;
    const auto   reciprocal         = kernel_test::reciprocal_space(kernel, wavevector);
    REQUIRE(reciprocal(0, 0) == Catch::Approx(prefactor));
    REQUIRE(reciprocal(0, 1) == Catch::Approx(2.0 * prefactor));
    REQUIRE(reciprocal(2, 2) == 0.0);

    const auto   self     = kernel_test::self(kernel);
    const double diagonal = 4.0 * alpha * alpha * alpha * std::numbers::inv_sqrtpi / 3.0;
    REQUIRE(self(0, 0) == Catch::Approx(diagonal));
    REQUIRE(self(1, 1) == Catch::Approx(diagonal));
    REQUIRE(self(0, 1) == 0.0);
}

TEST_CASE("Dipole zero mode supports vacuum and tin-foil boundaries", "[kernel][dipole]")
{
    const libewald::CartesianMultipoleKernel<1, 1>                   kernel(0.8);
    libewald::CartesianMultipoleKernel<1, 1>::zero_mode_context_type context;
    context.total_dipole(0)       = 1.0;
    context.total_dipole(1)       = 2.0;
    context.volume                = 10.0;
    context.external_permittivity = 1.0;

    const double vacuum_prefactor = 4.0 * std::numbers::pi / 30.0;
    const auto   vacuum_field     = kernel_test::zero_mode(kernel, context);
    REQUIRE(vacuum_field(0) == Catch::Approx(vacuum_prefactor));
    REQUIRE(vacuum_field(1) == Catch::Approx(2.0 * vacuum_prefactor));

    context.external_permittivity = std::numeric_limits<double>::infinity();
    const auto tin_foil_field     = kernel_test::zero_mode(kernel, context);
    REQUIRE(tin_foil_field(0) == 0.0);
    REQUIRE(tin_foil_field(1) == 0.0);
}
