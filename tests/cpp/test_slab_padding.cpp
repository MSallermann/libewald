#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/core/slab_padding.hpp>
#include <stdexcept>

TEST_CASE("Tensor convenience operations accept owning values and views", "[tensor_operations]")
{
    libewald::Tensor<double, 3> left;
    left(0) = 1.0;
    left(1) = 2.0;
    left(2) = 3.0;
    libewald::Tensor<double, 3> right;
    right(0) = 4.0;
    right(1) = 5.0;
    right(2) = 6.0;

    const libewald::TensorView<const double, 3> left_view = left.view();
    REQUIRE(libewald::tensor_dot(left_view, right) == Catch::Approx(32.0));
    const auto cross = libewald::tensor_cross(left, right.view());
    REQUIRE(cross(0) == Catch::Approx(-3.0));
    REQUIRE(cross(1) == Catch::Approx(6.0));
    REQUIRE(cross(2) == Catch::Approx(-3.0));
    REQUIRE(libewald::tensor_scale(left_view, 2.0)(1) == Catch::Approx(4.0));
    REQUIRE(libewald::tensor_add(left, right)(2) == Catch::Approx(9.0));
    REQUIRE(libewald::tensor_subtract(right, left_view)(0) == Catch::Approx(3.0));
    REQUIRE(libewald::tensor_norm(left) == Catch::Approx(std::sqrt(14.0)));
    REQUIRE(libewald::tensor_all_finite(left));

    libewald::TensorField<double, 3> field(2);
    field(0, 0)             = 1.0;
    field(1, 2)             = 2.0;
    const auto displacement = right.view();
    libewald::translate(field.view(), displacement);
    REQUIRE(field(0, 0) == Catch::Approx(5.0));
    REQUIRE(field(1, 2) == Catch::Approx(8.0));

    const auto copied = libewald::translated(field.view(), left_view);
    REQUIRE(copied(0, 1) == Catch::Approx(7.0));
    REQUIRE(copied(1, 0) == Catch::Approx(5.0));
}

TEST_CASE("Slab padding enlarges an orthorhombic cell and centers positions", "[slab_padding]")
{
    libewald::PeriodicCell<>::matrix_type lattice{};
    lattice(0, 0) = 10.0;
    lattice(1, 1) = 10.0;
    lattice(2, 2) = 5.0;
    const libewald::PeriodicCell cell(lattice);

    libewald::TensorField<double, 3> positions(2);
    positions(0, 0) = 1.0;
    positions(0, 1) = 2.0;
    positions(0, 2) = 1.0;
    positions(1, 0) = 3.0;
    positions(1, 1) = 4.0;
    positions(1, 2) = 2.5;

    const auto padded = libewald::pad_slab(cell, positions, 3.0);
    REQUIRE(padded.cell.lattice()(2, 2) == Catch::Approx(7.5));
    REQUIRE(padded.cell.volume() == Catch::Approx(750.0));
    REQUIRE(padded.positions(0, 0) == Catch::Approx(1.0));
    REQUIRE(padded.positions(0, 1) == Catch::Approx(2.0));
    REQUIRE(padded.positions(0, 2) == Catch::Approx(3.0));
    REQUIRE(padded.positions(1, 2) == Catch::Approx(4.5));
}

TEST_CASE("Slab padding preserves triclinic in-plane skew", "[slab_padding]")
{
    libewald::PeriodicCell<>::matrix_type lattice{};
    lattice(0, 0) = 10.0;
    lattice(1, 0) = 1.0;
    lattice(0, 1) = 2.0;
    lattice(1, 1) = 10.0;
    lattice(0, 2) = 1.0;
    lattice(1, 2) = 3.0;
    lattice(2, 2) = 5.0;
    const libewald::PeriodicCell cell(lattice);

    libewald::TensorField<double, 3> positions(2);
    positions(0, 0) = 1.0;
    positions(0, 1) = 2.0;
    positions(0, 2) = 1.0;
    positions(1, 0) = 3.0;
    positions(1, 1) = 4.0;
    positions(1, 2) = 2.0;

    const auto padded = libewald::pad_slab(cell, positions, 3.0);
    REQUIRE(padded.cell.lattice()(0, 2) == Catch::Approx(1.0));
    REQUIRE(padded.cell.lattice()(1, 2) == Catch::Approx(3.0));
    REQUIRE(padded.cell.lattice()(2, 2) == Catch::Approx(7.0));
    REQUIRE(padded.positions(0, 0) == Catch::Approx(1.0));
    REQUIRE(padded.positions(0, 1) == Catch::Approx(2.0));
    REQUIRE(padded.positions(0, 2) == Catch::Approx(3.0));
    REQUIRE(padded.positions(1, 2) == Catch::Approx(4.0));
}

TEST_CASE("Slab padding validates its inputs", "[slab_padding]")
{
    libewald::PeriodicCell<>::matrix_type lattice{};
    lattice(0, 0) = 4.0;
    lattice(1, 1) = 4.0;
    lattice(2, 2) = 4.0;
    const libewald::PeriodicCell cell(lattice);

    libewald::TensorField<double, 3> empty;
    REQUIRE_THROWS_AS(libewald::pad_slab(cell, empty, 1.0), std::invalid_argument);

    libewald::TensorField<double, 3> positions(1);
    REQUIRE_THROWS_AS(libewald::pad_slab(cell, positions, -1.0), std::invalid_argument);

    libewald::Tensor<double, 3> in_plane_normal;
    in_plane_normal(0) = 1.0;
    REQUIRE_THROWS_AS(libewald::pad_slab(cell, positions, 1.0, in_plane_normal),
                      std::invalid_argument);
}
