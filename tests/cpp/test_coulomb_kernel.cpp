#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/kernels/coulomb_potential.hpp>
#include <numbers>

#include "../common/kernel_value.hpp"

TEST_CASE("Coulomb potential kernel evaluates every Ewald contribution", "[kernel][coulomb]")
{
    const double                             alpha = 0.7;
    const libewald::CoulombPotentialKernel<> kernel(alpha);

    libewald::CoulombPotentialKernel<>::coordinate_type displacement;
    displacement(0) = 2.0;
    REQUIRE(kernel_test::real_space(kernel, displacement)() == Catch::Approx(std::erfc(1.4) / 2.0));

    libewald::CoulombPotentialKernel<>::coordinate_type wavevector;
    wavevector(0)                   = 1.0;
    wavevector(1)                   = 2.0;
    const double wavevector_squared = 5.0;
    const double reciprocal         = 4.0 * std::numbers::pi *
                                      std::exp(-wavevector_squared / (4.0 * alpha * alpha)) /
                                      wavevector_squared;
    REQUIRE(kernel_test::reciprocal_space(kernel, wavevector)() == Catch::Approx(reciprocal));
    REQUIRE(kernel_test::self(kernel)() == Catch::Approx(2.0 * alpha * std::numbers::inv_sqrtpi));
    REQUIRE(kernel_test::zero_mode(kernel, {})() == 0.0);
}
