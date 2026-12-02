#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/ewald_sum.hpp>
#include <libewald/kernels/coulomb.hpp>
#include <libewald/kernels/dipole_dipole.hpp>
#include <numbers>

namespace
{

libewald::PeriodicCell reciprocal_unit_cell()
{
    libewald::PeriodicCell::matrix_type lattice;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        lattice(axis, axis) = 2.0 * std::numbers::pi;
    }
    return libewald::PeriodicCell(lattice);
}

}  // namespace

TEST_CASE("Complete Coulomb Ewald sum combines all contributions", "[ewald_sum]")
{
    constexpr double                                            alpha = 0.7;
    const auto                                                  cell  = reciprocal_unit_cell();
    const libewald::CoulombChargeKernel                         kernel(alpha);
    const libewald::CoulombChargeKernel::zero_mode_context_type zero_mode_context;

    libewald::TensorField<double, 3> positions(2);
    positions(1, 0) = 0.5 * std::numbers::pi;
    libewald::TensorField<double> charges(2);
    charges(0) = 1.0;
    charges(1) = -1.0;

    const auto result = libewald::ewald_sum(cell,
                                            kernel,
                                            positions,
                                            charges,
                                            libewald::EwaldCutoffs{
                                                .real_space       = 2.0,
                                                .reciprocal_space = 1.01,
                                            },
                                            zero_mode_context);

    const double separation       = 0.5 * std::numbers::pi;
    const double real_pair        = std::erfc(alpha * separation) / separation;
    const double reciprocal_value = 4.0 * std::numbers::pi * std::exp(-1.0 / (4.0 * alpha * alpha));
    const double self_value       = 2.0 * alpha * std::numbers::inv_sqrtpi;
    const double expected = -real_pair + 2.0 * reciprocal_value / cell.volume() - self_value;

    REQUIRE(result.size() == 2);
    REQUIRE(result(0) == Catch::Approx(expected));
    REQUIRE(result(1) == Catch::Approx(-expected));
}

TEST_CASE("Complete dipole Ewald sum includes its boundary zero mode", "[ewald_sum]")
{
    constexpr double                   alpha = 0.8;
    const auto                         cell  = reciprocal_unit_cell();
    const libewald::DipoleDipoleKernel kernel(alpha);

    libewald::TensorField<double, 3> positions(1);
    positions(0, 0) = 0.3;
    positions(0, 1) = -0.2;
    positions(0, 2) = 0.4;
    double                                     source_storage[4]{1.0, 2.0, -1.0, 0.0};
    libewald::TensorFieldView<const double, 3> dipoles(source_storage, 1, {4, 1});

    libewald::DipoleDipoleKernel::zero_mode_context_type zero_mode_context;
    for (std::size_t component = 0; component < 3; ++component)
    {
        zero_mode_context.total_dipole(component) = dipoles(0, component);
    }
    zero_mode_context.volume                = cell.volume();
    zero_mode_context.external_permittivity = 1.0;

    // Both cutoffs lie below the first nonzero lattice-vector norm, leaving
    // only the self correction and the vacuum-boundary zero mode.
    const auto   result    = libewald::ewald_sum(cell,
                                                 kernel,
                                                 positions,
                                                 dipoles,
                                                 libewald::EwaldCutoffs{
                                                     .real_space       = 0.5,
                                                     .reciprocal_space = 0.5,
                                                 },
                                                 zero_mode_context);
    const double prefactor = 4.0 * alpha * alpha * alpha * std::numbers::inv_sqrtpi / 3.0 -
                             4.0 * std::numbers::pi / (3.0 * cell.volume());

    for (std::size_t component = 0; component < 3; ++component)
    {
        REQUIRE(result(0, component) == Catch::Approx(prefactor * dipoles(0, component)));
    }
}
