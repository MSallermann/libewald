#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/core/lattice_vectors.hpp>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

using libewald::PeriodicCell;

namespace
{

PeriodicCell<> cubic_cell(double side_length)
{
    PeriodicCell<>::matrix_type lattice;
    lattice(0, 0) = side_length;
    lattice(1, 1) = side_length;
    lattice(2, 2) = side_length;
    return PeriodicCell<>(lattice);
}

}  // namespace

TEST_CASE("Reciprocal vector generation returns both signs and omits zero", "[lattice_vectors]")
{
    const auto cell    = cubic_cell(2.0 * std::numbers::pi);
    const auto vectors = libewald::reciprocal_space_vectors(cell, 1.1);

    REQUIRE(vectors.size() == 6);
    for (const auto& vector : vectors)
    {
        REQUIRE(std::hypot(vector(0), vector(1), vector(2)) == Catch::Approx(1.0));
    }
}

TEST_CASE("Real-space generation finds images that cross a periodic boundary", "[lattice_vectors]")
{
    const auto                  cell = cubic_cell(10.0);
    PeriodicCell<>::vector_type displacement;
    displacement(0) = 9.0;

    const auto vectors = libewald::real_space_vectors(cell, displacement, 1.1);
    REQUIRE(vectors.size() == 1);
    REQUIRE(vectors.front()(0) == Catch::Approx(-1.0));
    REQUIRE(vectors.front()(1) == 0.0);
    REQUIRE(vectors.front()(2) == 0.0);
}

TEST_CASE("Real-space generation includes every nearby image and the origin", "[lattice_vectors]")
{
    const auto                  cell = cubic_cell(2.0);
    PeriodicCell<>::vector_type displacement;
    const auto                  vectors = libewald::real_space_vectors(cell, displacement, 2.01);

    REQUIRE(vectors.size() == 7);
    std::size_t zero_count = 0;
    for (const auto& vector : vectors)
    {
        if (vector(0) == 0.0 && vector(1) == 0.0 && vector(2) == 0.0)
        {
            ++zero_count;
        }
        REQUIRE(std::hypot(vector(0), vector(1), vector(2)) <= 2.01);
    }
    REQUIRE(zero_count == 1);
}

TEST_CASE("Cached real-space translations reproduce per-displacement enumeration",
          "[lattice_vectors]")
{
    PeriodicCell<>::matrix_type lattice;
    lattice(0, 0) = 2.0;
    lattice(0, 1) = 0.3;
    lattice(1, 1) = 1.7;
    lattice(1, 2) = 0.2;
    lattice(2, 2) = 2.4;
    const PeriodicCell<> cell(lattice);

    PeriodicCell<>::vector_type displacement;
    displacement(0)         = 1.1;
    displacement(1)         = -0.8;
    displacement(2)         = 0.35;
    constexpr double cutoff = 2.3;

    const auto translations = libewald::real_space_lattice_translations(cell, cutoff);
    std::vector<PeriodicCell<>::vector_type> cached;
    libewald::for_each_cached_real_space_vector(cell,
                                                displacement,
                                                translations,
                                                cutoff,
                                                [&cached](const auto& vector)
                                                { cached.push_back(vector); });
    const auto direct = libewald::real_space_vectors(cell, displacement, cutoff);

    const auto components = [](const auto& vector)
    { return std::array<double, 3>{vector(0), vector(1), vector(2)}; };
    std::vector<std::array<double, 3>> cached_components;
    std::vector<std::array<double, 3>> direct_components;
    for (const auto& vector : cached)
    {
        cached_components.push_back(components(vector));
    }
    for (const auto& vector : direct)
    {
        direct_components.push_back(components(vector));
    }
    std::sort(cached_components.begin(), cached_components.end());
    std::sort(direct_components.begin(), direct_components.end());
    REQUIRE(cached_components == direct_components);
}

TEST_CASE("Vector generation handles cancellations in a skew cell", "[lattice_vectors]")
{
    PeriodicCell<>::matrix_type lattice;
    lattice(0, 0) = 1.0;
    lattice(0, 1) = 0.9;
    lattice(1, 1) = 0.1;
    lattice(2, 2) = 0.5;
    const PeriodicCell<> cell(lattice);

    PeriodicCell<>::vector_type displacement;
    const auto real_vectors = libewald::real_space_vectors(cell, displacement, 0.15);
    REQUIRE(real_vectors.size() == 3);

    // b_0 and b_1 are individually long, but b_0 + b_1 is inside the cutoff.
    const auto reciprocal_vectors = libewald::reciprocal_space_vectors(cell, 9.0);
    REQUIRE(reciprocal_vectors.size() == 2);
    for (const auto& vector : reciprocal_vectors)
    {
        REQUIRE(std::hypot(vector(0), vector(1), vector(2)) ==
                Catch::Approx(2.0 * std::numbers::pi * std::sqrt(2.0)));
    }
}

TEST_CASE("Vector generators reject invalid cutoffs", "[lattice_vectors]")
{
    const auto                  cell = cubic_cell(2.0);
    PeriodicCell<>::vector_type displacement;

    REQUIRE_THROWS_AS(libewald::real_space_vectors(cell, displacement, 0.0), std::invalid_argument);
    REQUIRE_THROWS_AS(libewald::real_space_lattice_translations(cell, 0.0), std::invalid_argument);
    REQUIRE_THROWS_AS(libewald::reciprocal_space_vectors(cell, -1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(
        libewald::reciprocal_space_vectors(cell, std::numeric_limits<double>::infinity()),
        std::invalid_argument);
}
