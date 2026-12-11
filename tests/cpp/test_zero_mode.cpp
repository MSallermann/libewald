#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/ewald/summation/zero_mode.hpp>
#include <libewald/execution/host.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <numbers>

TEST_CASE("Coulomb zero mode fixes the average potential to zero", "[zero_mode]")
{
    const libewald::CoulombPotentialKernel<>                         kernel(0.7);
    const libewald::CoulombPotentialKernel<>::zero_mode_context_type context;

    libewald::TensorField<double> contribution(3);
    libewald::zero_mode_into(kernel, context, contribution.view(), libewald::SerialExecutor{});
    REQUIRE(contribution.size() == 3);
    for (std::size_t particle = 0; particle < contribution.size(); ++particle)
    {
        REQUIRE(contribution(particle) == 0.0);
    }
}

TEST_CASE("Dipole zero mode is a uniform boundary-dependent field", "[zero_mode]")
{
    const libewald::CartesianMultipoleKernel<1, 0>                   kernel(0.8);
    libewald::CartesianMultipoleKernel<1, 0>::zero_mode_context_type context;
    context.total_dipole(0)       = 1.0;
    context.total_dipole(1)       = -2.0;
    context.total_dipole(2)       = 0.5;
    context.volume                = 7.0;
    context.external_permittivity = 1.0;

    libewald::TensorField<double, 3> contribution(2);
    libewald::zero_mode_into(kernel, context, contribution.view(), libewald::SerialExecutor{});
    const double prefactor = -4.0 * std::numbers::pi / (3.0 * context.volume);
    for (std::size_t particle = 0; particle < contribution.size(); ++particle)
    {
        for (std::size_t component = 0; component < 3; ++component)
        {
            REQUIRE(contribution(particle, component) ==
                    Catch::Approx(prefactor * context.total_dipole(component)));
        }
    }
}

TEST_CASE("Zero mode can produce an empty result field", "[zero_mode]")
{
    const libewald::CoulombPotentialKernel<>                         kernel(0.7);
    const libewald::CoulombPotentialKernel<>::zero_mode_context_type context;

    libewald::TensorField<double> contribution;
    libewald::zero_mode_into(kernel, context, contribution.view(), libewald::SerialExecutor{});
    REQUIRE(contribution.empty());
}
