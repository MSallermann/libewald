#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/kernels/coulomb.hpp>
#include <numbers>

TEST_CASE("Coulomb charge kernel evaluates every Ewald contribution", "[kernel][coulomb]")
{
    const double                        alpha = 0.7;
    const libewald::CoulombChargeKernel kernel(alpha);

    libewald::CoulombChargeKernel::coordinate_type displacement;
    displacement(0) = 2.0;
    REQUIRE(kernel.real_space(displacement)() == Catch::Approx(std::erfc(1.4) / 2.0));

    libewald::CoulombChargeKernel::coordinate_type wavevector;
    wavevector(0)                   = 1.0;
    wavevector(1)                   = 2.0;
    const double wavevector_squared = 5.0;
    const double reciprocal         = 4.0 * std::numbers::pi *
                                      std::exp(-wavevector_squared / (4.0 * alpha * alpha)) /
                                      wavevector_squared;
    REQUIRE(kernel.reciprocal_space(wavevector)() == Catch::Approx(reciprocal));
    REQUIRE(kernel.self()() == Catch::Approx(2.0 * alpha * std::numbers::inv_sqrtpi));
    REQUIRE(kernel.zero_mode({})() == 0.0);
}
