#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/kernels/coulomb.hpp>
#include <libewald/kernels/dipole_dipole.hpp>
#include <libewald/reciprocal_space_sum.hpp>
#include <numbers>
#include <stdexcept>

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

TEST_CASE("Reciprocal-space sum accumulates split-real Coulomb structure factors",
          "[reciprocal_space_sum]")
{
    const auto                          cell = reciprocal_unit_cell();
    const libewald::CoulombChargeKernel kernel(0.7);

    libewald::TensorField<double, 3> positions(2);
    positions(1, 0) = 0.5 * std::numbers::pi;
    libewald::TensorField<double> charges(2);
    charges(0) = 1.0;
    charges(1) = 2.0;

    // The cutoff contains the six unit reciprocal vectors. The x pair has a
    // phase difference of pi/2; the other four vectors have zero phase difference.
    const auto result = libewald::reciprocal_space_sum(cell, kernel, positions, charges, 1.01);
    libewald::CoulombChargeKernel::coordinate_type unit_wavevector;
    unit_wavevector(0)             = 1.0;
    const double reciprocal_kernel = kernel.reciprocal_space(unit_wavevector)();

    REQUIRE(result(0) == Catch::Approx(14.0 * reciprocal_kernel / cell.volume()));
    REQUIRE(result(1) == Catch::Approx(16.0 * reciprocal_kernel / cell.volume()));
}

TEST_CASE("Reciprocal-space sum contracts tensor-valued dipole structure factors",
          "[reciprocal_space_sum]")
{
    const auto                         cell = reciprocal_unit_cell();
    const libewald::DipoleDipoleKernel kernel(0.8);

    // Use padded field views and a nonzero position to exercise strided input
    // together with both the sine and cosine structure-factor accumulators.
    double                                     position_storage[4]{0.3, -0.2, 0.4, 0.0};
    libewald::TensorFieldView<const double, 3> positions(position_storage, 1, {4, 1});
    double                                     source_storage[4]{1.0, 2.0, -1.0, 0.0};
    libewald::TensorFieldView<const double, 3> dipoles(source_storage, 1, {4, 1});

    const auto   result = libewald::reciprocal_space_sum(cell, kernel, positions, dipoles, 1.01);
    const double diagonal_sum = -8.0 * std::numbers::pi * std::exp(-1.0 / (4.0 * 0.8 * 0.8));

    for (std::size_t component = 0; component < 3; ++component)
    {
        REQUIRE(result(0, component) ==
                Catch::Approx(diagonal_sum * source_storage[component] / cell.volume()));
    }
}

TEST_CASE("Reciprocal-space sum validates its input sizes and cutoff", "[reciprocal_space_sum]")
{
    const auto                          cell = reciprocal_unit_cell();
    const libewald::CoulombChargeKernel kernel(0.7);

    libewald::TensorField<double, 3> positions(1);
    libewald::TensorField<double>    charges;
    REQUIRE_THROWS_AS(libewald::reciprocal_space_sum(cell, kernel, positions, charges, 1.0),
                      std::invalid_argument);

    libewald::TensorField<double, 3> empty_positions;
    REQUIRE_THROWS_AS(libewald::reciprocal_space_sum(cell, kernel, empty_positions, charges, 0.0),
                      std::invalid_argument);
}
