#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/dipole_field.hpp>
#include <libewald/self_correction.hpp>
#include <numbers>

TEST_CASE("Self correction subtracts the Coulomb self interaction", "[self_correction]")
{
    constexpr double                       alpha = 0.7;
    const libewald::CoulombPotentialKernel kernel(alpha);
    libewald::TensorField<double>          charges(2);
    charges(0) = 2.0;
    charges(1) = -3.0;

    const auto   correction = libewald::self_correction(kernel, charges);
    const double self_value = 2.0 * alpha * std::numbers::inv_sqrtpi;

    REQUIRE(correction.size() == 2);
    REQUIRE(correction(0) == Catch::Approx(-2.0 * self_value));
    REQUIRE(correction(1) == Catch::Approx(3.0 * self_value));
}

TEST_CASE("Self correction contracts a strided dipole field", "[self_correction]")
{
    constexpr double                  alpha = 0.8;
    const libewald::DipoleFieldKernel kernel(alpha);
    double                            source_storage[8]{1.0, 2.0, -1.0, 0.0, -2.0, 0.5, 3.0, 0.0};
    libewald::TensorFieldView<const double, 3> dipoles(source_storage, 2, {4, 1});

    const auto   correction = libewald::self_correction(kernel, dipoles);
    const double correction_prefactor =
        4.0 * alpha * alpha * alpha * std::numbers::inv_sqrtpi / 3.0;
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
    const libewald::CoulombPotentialKernel kernel(0.7);
    const libewald::TensorField<double>    charges;

    const auto correction = libewald::self_correction(kernel, charges);
    REQUIRE(correction.empty());
}
