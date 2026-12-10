#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/core/periodic_cell.hpp>
#include <numbers>
#include <stdexcept>

using libewald::PeriodicCell;

TEST_CASE("An orthorhombic periodic cell provides its derived geometry", "[periodic_cell]")
{
    PeriodicCell<>::matrix_type lattice;
    lattice(0, 0) = 2.0;
    lattice(1, 1) = 3.0;
    lattice(2, 2) = 4.0;

    const PeriodicCell<> cell(lattice);
    REQUIRE(cell.volume() == Catch::Approx(24.0));
    REQUIRE(cell.inverse_lattice()(0, 0) == Catch::Approx(0.5));
    REQUIRE(cell.inverse_lattice()(1, 1) == Catch::Approx(1.0 / 3.0));
    REQUIRE(cell.inverse_lattice()(2, 2) == Catch::Approx(0.25));
    REQUIRE(cell.reciprocal_lattice()(0, 0) == Catch::Approx(std::numbers::pi));
    REQUIRE(cell.reciprocal_lattice()(1, 1) == Catch::Approx(2.0 * std::numbers::pi / 3.0));
    REQUIRE(cell.reciprocal_lattice()(2, 2) == Catch::Approx(std::numbers::pi / 2.0));
}

TEST_CASE("A triclinic periodic cell converts coordinates in both directions", "[periodic_cell]")
{
    PeriodicCell<>::matrix_type lattice;
    lattice(0, 0) = 2.0;
    lattice(0, 1) = 0.5;
    lattice(0, 2) = 0.25;
    lattice(1, 1) = 3.0;
    lattice(1, 2) = 0.75;
    lattice(2, 2) = 4.0;
    const PeriodicCell<> cell(lattice);

    PeriodicCell<>::vector_type fractional;
    fractional(0) = 0.2;
    fractional(1) = -0.4;
    fractional(2) = 0.5;

    const auto cartesian = cell.fractional_to_cartesian(fractional);
    REQUIRE(cartesian(0) == Catch::Approx(0.325));
    REQUIRE(cartesian(1) == Catch::Approx(-0.825));
    REQUIRE(cartesian(2) == Catch::Approx(2.0));

    const auto recovered = cell.cartesian_to_fractional(cartesian);
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        REQUIRE(recovered(axis) == Catch::Approx(fractional(axis)));
    }
}

TEST_CASE("Real and reciprocal cell vectors have the two-pi duality", "[periodic_cell]")
{
    PeriodicCell<>::matrix_type lattice;
    lattice(0, 0) = 2.0;
    lattice(0, 1) = 0.5;
    lattice(0, 2) = -0.25;
    lattice(1, 0) = 0.2;
    lattice(1, 1) = 3.0;
    lattice(1, 2) = 0.75;
    lattice(2, 0) = -0.1;
    lattice(2, 1) = 0.4;
    lattice(2, 2) = 4.0;
    const PeriodicCell<> cell(lattice);

    for (std::size_t reciprocal_vector = 0; reciprocal_vector < 3; ++reciprocal_vector)
    {
        for (std::size_t real_vector = 0; real_vector < 3; ++real_vector)
        {
            double dot_product = 0.0;
            for (std::size_t component = 0; component < 3; ++component)
            {
                dot_product += cell.reciprocal_lattice()(component, reciprocal_vector) *
                               cell.lattice()(component, real_vector);
            }
            const double expected = reciprocal_vector == real_vector ? 2.0 * std::numbers::pi : 0.0;
            REQUIRE(dot_product == Catch::Approx(expected).margin(1.0e-12));
        }
    }
}

TEST_CASE("A singular matrix does not define a periodic cell", "[periodic_cell]")
{
    PeriodicCell<>::matrix_type lattice;
    lattice(0, 0) = 1.0;
    lattice(1, 0) = 2.0;
    lattice(2, 0) = 3.0;
    REQUIRE_THROWS_AS(PeriodicCell<>(lattice), std::invalid_argument);
}
