#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/core/neighbor_list.hpp>
#include <libewald/ewald/summation/real_space.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <stdexcept>

#include "../common/kernel_value.hpp"
#include "../common/real_space_reference.hpp"

namespace
{

libewald::PeriodicCell<> cubic_cell(double side_length)
{
    libewald::PeriodicCell<>::matrix_type lattice;
    lattice(0, 0) = side_length;
    lattice(1, 1) = side_length;
    lattice(2, 2) = side_length;
    return libewald::PeriodicCell<>(lattice);
}

}  // namespace

TEST_CASE("Real-space sum accumulates Coulomb pair contributions", "[real_space_sum]")
{
    using Kernel      = libewald::CoulombPotentialKernel<>;
    const auto   cell = cubic_cell(10.0);
    const Kernel kernel(0.7);

    libewald::TensorField<double, 3> positions(2);
    positions(1, 0) = 1.0;
    libewald::TensorField<double> sources(2);
    sources(0) = 2.0;
    sources(1) = -3.0;

    const auto result = test_support::real_space_reference(
        cell, kernel, positions, sources, 1.1, libewald::AllPairsNeighborList(positions.size()));
    const auto screened_inverse_distance = std::erfc(0.7);
    REQUIRE(result.size() == 2);
    REQUIRE(result(0) == Catch::Approx(-3.0 * screened_inverse_distance));
    REQUIRE(result(1) == Catch::Approx(2.0 * screened_inverse_distance));
}

TEST_CASE("Real-space sum excludes only the central self interaction", "[real_space_sum]")
{
    using Kernel      = libewald::CoulombPotentialKernel<>;
    const auto   cell = cubic_cell(2.0);
    const Kernel kernel(0.5);

    libewald::TensorField<double, 3> positions(1);
    libewald::TensorField<double>    sources(1);
    sources(0) = 1.0;

    const auto result = test_support::real_space_reference(
        cell, kernel, positions, sources, 2.01, libewald::AllPairsNeighborList(positions.size()));
    REQUIRE(result(0) == Catch::Approx(3.0 * std::erfc(1.0)));
}

TEST_CASE("Real-space sum contracts tensor-valued dipole interactions", "[real_space_sum]")
{
    using Kernel      = libewald::CartesianMultipoleKernel<1, 1>;
    const auto   cell = cubic_cell(10.0);
    const Kernel kernel(0.6);

    // Exercise external strided fields as algorithm inputs.
    double position_storage[8]{};
    position_storage[4] = 1.0;
    libewald::TensorFieldView<const double, 3> positions(position_storage, 2, {4, 1});
    double                                     source_storage[8]{};
    source_storage[4] = 2.0;
    libewald::TensorFieldView<const double, 3> sources(source_storage, 2, {4, 1});

    Kernel::coordinate_type displacement;
    displacement(0) = -1.0;
    const auto expected =
        libewald::contract(kernel_test::real_space(kernel, displacement), sources[1]);
    const auto result = test_support::real_space_reference(
        cell, kernel, positions, sources, 1.1, libewald::AllPairsNeighborList(positions.size()));

    for (std::size_t component = 0; component < Kernel::result_type::size; ++component)
    {
        REQUIRE(result(0, component) == Catch::Approx(expected.data()[component]));
        REQUIRE(result(1, component) == 0.0);
    }
}

TEST_CASE("Real-space sum validates its input sizes and cutoff", "[real_space_sum]")
{
    using Kernel      = libewald::CoulombPotentialKernel<>;
    const auto   cell = cubic_cell(10.0);
    const Kernel kernel(0.7);

    libewald::TensorField<double, 3> positions(1);
    libewald::TensorField<double>    sources;
    REQUIRE_THROWS_AS(
        test_support::real_space_reference(cell,
                                           kernel,
                                           positions,
                                           sources,
                                           1.0,
                                           libewald::AllPairsNeighborList(positions.size())),
        std::invalid_argument);

    libewald::TensorField<double, 3> empty_positions;
    REQUIRE_THROWS_AS(
        test_support::real_space_reference(cell,
                                           kernel,
                                           empty_positions,
                                           sources,
                                           0.0,
                                           libewald::AllPairsNeighborList(empty_positions.size())),
        std::invalid_argument);
}
