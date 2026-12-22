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

TEST_CASE("All-pairs traversal preserves image order and row partitioning", "[real_space_sum]")
{
    const auto check = []<class Real>()
    {
        using namespace libewald;
        Tensor<Real, 3, 3> lattice;
        lattice(0, 0) = Real{2};
        lattice(1, 1) = Real{3};
        lattice(2, 2) = Real{-2};
        lattice(0, 1) = Real{.5};
        lattice(1, 2) = Real{.25};
        const PeriodicCell<Real> cell(lattice);
        // Negative particle stride, unwrapped coordinates and coincident particles.
        Real                     storage[25]{};
        TensorFieldView<Real, 3> positions(storage + 20, 5, {-5, 1});
        for (std::size_t p = 0; p < positions.size(); ++p)
            for (std::size_t a = 0; a < 3; ++a) positions(p, a) = Real(.125 * p + .25 * a);
        for (std::size_t a = 0; a < 3; ++a)
        {
            positions(1, a) = positions(0, a);
            positions(3, a) += 3 * lattice(a, 1) - 2 * lattice(a, 2);
        }
        for (Real cutoff : {Real{.25}, Real{2}, Real{4}})
        {
            const auto translations = real_space_lattice_translations(cell, cutoff);
            const auto rows =
                AllPairsNeighborList(positions.size())
                    .with_translations(translations.data(), translations.size(), sizeof(Real));
            for (std::size_t target = 0; target < positions.size(); ++target)
                for (std::size_t stride : {1, 2, 7})
                    for (std::size_t first = 0; first < stride; ++first)
                    {
                        using Entry = std::pair<std::size_t, Tensor<Real, 3>>;
                        std::vector<Entry> expected, actual;
                        const auto         row = rows.neighbors(target);
                        for (std::size_t i = first; i < row.size(); i += stride)
                        {
                            const auto      entry = row[i];
                            Tensor<Real, 3> displacement;
                            for (std::size_t a = 0; a < 3; ++a)
                                displacement(a) = positions(target, a) - positions(entry.source, a);
                            auto image =
                                libewald::detail::centered_displacement(cell, displacement);
                            for (std::size_t a = 0; a < 3; ++a)
                                image(a) += translations[entry.translation](a);
                            if (libewald::detail::squared_norm(image) <= cutoff * cutoff &&
                                (target != entry.source ||
                                 !libewald::summation::is_zero_vector(image)))
                                expected.emplace_back(entry.source, image);
                        }
                        libewald::summation::visit_real_space_pairs(
                            cell,
                            cutoff,
                            positions,
                            rows,
                            target,
                            [&](std::size_t source, const auto& image)
                            { actual.emplace_back(source, image); },
                            first,
                            stride);
                        REQUIRE(actual.size() == expected.size());
                        for (std::size_t i = 0; i < actual.size(); ++i)
                        {
                            REQUIRE(actual[i].first == expected[i].first);
                            for (std::size_t a = 0; a < 3; ++a)
                                REQUIRE(actual[i].second(a) == expected[i].second(a));
                        }
                    }
        }
    };
    check.template operator()<float>();
    check.template operator()<double>();
}
