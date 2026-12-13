#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/ewald/summation/self_correction.hpp>
#include <libewald/execution/host.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <numbers>

TEST_CASE("Self correction subtracts the Coulomb self interaction", "[self_correction]")
{
    constexpr double                         alpha = 0.7;
    const libewald::CoulombPotentialKernel<> kernel(alpha);
    libewald::TensorField<double>            charges(2);
    charges(0) = 2.0;
    charges(1) = -3.0;

    libewald::TensorField<double> correction(charges.size());
    libewald::self_correction_into(kernel, charges, correction.view(), libewald::SerialExecutor{});
    const double self_value = 2.0 * alpha * std::numbers::inv_sqrtpi;

    REQUIRE(correction.size() == 2);
    REQUIRE(correction(0) == Catch::Approx(-2.0 * self_value));
    REQUIRE(correction(1) == Catch::Approx(3.0 * self_value));
}

TEST_CASE("Self correction contracts a strided dipole field", "[self_correction]")
{
    constexpr double                               alpha = 0.8;
    const libewald::CartesianMultipoleKernel<1, 1> kernel(alpha);
    double source_storage[8]{1.0, 2.0, -1.0, 0.0, -2.0, 0.5, 3.0, 0.0};
    libewald::TensorFieldView<const double, 3> dipoles(source_storage, 2, {4, 1});

    double                               correction_storage[8]{};
    libewald::TensorFieldView<double, 3> correction(correction_storage, 2, {4, 1});
    libewald::self_correction_into(kernel, dipoles, correction, libewald::SerialExecutor{});
    const double correction_prefactor =
        -4.0 * alpha * alpha * alpha * std::numbers::inv_sqrtpi / 3.0;
    for (std::size_t particle = 0; particle < dipoles.size(); ++particle)
    {
        for (std::size_t component = 0; component < 3; ++component)
        {
            REQUIRE(correction(particle, component) ==
                    Catch::Approx(correction_prefactor * dipoles(particle, component)));
        }
    }
}

TEST_CASE("Self correction preserves an empty field", "[self_correction]")
{
    const libewald::CoulombPotentialKernel<> kernel(0.7);
    const libewald::TensorField<double>      charges;

    libewald::TensorField<double> correction;
    libewald::self_correction_into(kernel, charges, correction.view(), libewald::SerialExecutor{});
    REQUIRE(correction.empty());
}
