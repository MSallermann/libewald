#include <array>
#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/core/neighbor_list.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/summation/real_space.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <numbers>
#include <vector>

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

TEST_CASE("Custom neighbor providers filter real-space source pairs", "[neighbor_list]")
{
    const auto                               cell = cubic_cell(10.0);
    const libewald::CoulombPotentialKernel<> kernel(0.7);

    libewald::TensorField<double, 3> positions(2);
    positions(1, 0) = 1.0;
    libewald::TensorField<double> charges(2);
    charges(0) = 2.0;
    charges(1) = -3.0;

    const std::size_t                    offsets[]       = {0, 1, 2};
    const std::size_t                    sources[]       = {1, 0};
    const std::size_t                    image_indices[] = {0, 0};
    const libewald::Tensor<double, 3>    translations[]  = {libewald::Tensor<double, 3>{}};
    const libewald::ExternalNeighborList neighbors(
        offsets, 1, sources, 1, image_indices, 1, 2, translations, 1);
    const auto filtered =
        test_support::real_space_reference(cell, kernel, positions, charges, 1.1, neighbors);
    const auto direct = test_support::real_space_reference(
        cell, kernel, positions, charges, 1.1, libewald::AllPairsNeighborList(positions.size()));

    REQUIRE(filtered(0) == Catch::Approx(direct(0)));
    REQUIRE(filtered(1) == Catch::Approx(direct(1)));
}

TEST_CASE("Indexed neighbor rows preserve periodic images and signed strides", "[neighbor_list]")
{
    std::array<libewald::Tensor<double, 3>, 2> translations{};
    const auto all = libewald::AllPairsNeighborList(3).with_translations(
        translations.data(), translations.size(), sizeof(double));
    const auto all_row = all.neighbors(0);
    REQUIRE(all_row.size() == 6);
    for (std::size_t i = 0; i < all_row.size(); ++i)
    {
        REQUIRE(all_row[i].source == i / 2);
        REQUIRE(all_row[i].translation == i % 2);
    }
    const std::size_t                    offsets[] = {0, 0, 1, 3};
    const std::size_t                    sources[] = {2, 99, 0, 99, 1};
    const std::size_t                    images[]  = {1, 99, 0, 99, 1};
    const libewald::ExternalNeighborList external(
        offsets, 1, sources + 4, -2, images + 4, -2, 3, translations.data(), translations.size());
    REQUIRE(external.neighbors(0).size() == 0);
    REQUIRE(external.neighbors(1)[0].source == 1);
    const auto row = external.neighbors(2);
    REQUIRE(row.size() == 2);
    REQUIRE(row[0].source == 0);
    REQUIRE(row[0].translation == 0);
    REQUIRE(row[1].source == 2);
    REQUIRE(row[1].translation == 1);
}

TEST_CASE("Verlet neighbor list remains valid inside its skin", "[neighbor_list]")
{
    const auto                               cell = cubic_cell(10.0);
    const libewald::CoulombPotentialKernel<> kernel(0.7);
    libewald::TensorField<double, 3>         positions(2);
    positions(1, 0) = 1.0;

    libewald::VerletNeighborList<> neighbors;
    const libewald::OpenMPExecutor executor{2};
    neighbors.rebuild(cell, positions, 1.1, 0.5, executor);
    REQUIRE(neighbors.particle_count() == positions.size());
    REQUIRE(neighbors.neighbors(0).size() == 2);
    REQUIRE_FALSE(neighbors.needs_rebuild(cell, positions, 1.1, executor));

    positions(1, 0) = 1.2;
    REQUIRE_FALSE(neighbors.needs_rebuild(cell, positions, 1.1, executor));

    libewald::TensorField<double> charges(2);
    charges(0) = 2.0;
    charges(1) = -3.0;
    const auto filtered =
        test_support::real_space_reference(cell, kernel, positions, charges, 1.1, neighbors);
    const auto direct = test_support::real_space_reference(
        cell, kernel, positions, charges, 1.1, libewald::AllPairsNeighborList(positions.size()));
    REQUIRE(filtered(0) == Catch::Approx(direct(0)));
    REQUIRE(filtered(1) == Catch::Approx(direct(1)));

    positions(1, 0) = 1.3;
    REQUIRE(neighbors.needs_rebuild(cell, positions, 1.1, executor));
    REQUIRE(neighbors.needs_rebuild(cubic_cell(11.0), positions, 1.1, executor));
}

TEST_CASE("Verlet neighbor list includes noncentral periodic self images", "[neighbor_list]")
{
    const auto                               cell = cubic_cell(2.0);
    const libewald::CoulombPotentialKernel<> kernel(0.5);
    libewald::TensorField<double, 3>         positions(1);
    libewald::TensorField<double>            charges(1);
    charges(0) = 1.0;

    libewald::VerletNeighborList<> neighbors;
    neighbors.rebuild(cell, positions, 2.01, 0.1, libewald::OpenMPExecutor{2});
    REQUIRE(neighbors.neighbors(0).size() == 7);

    const auto filtered =
        test_support::real_space_reference(cell, kernel, positions, charges, 2.01, neighbors);
    const auto direct = test_support::real_space_reference(
        cell, kernel, positions, charges, 2.01, libewald::AllPairsNeighborList(positions.size()));
    REQUIRE(filtered(0) == Catch::Approx(direct(0)));
}

TEST_CASE("Prepared Ewald sum accepts a reusable neighbor list", "[neighbor_list]")
{
    const auto                               cell = cubic_cell(2.0 * std::numbers::pi);
    const libewald::CoulombPotentialKernel<> kernel(0.7);
    constexpr libewald::EwaldCutoffs<>       cutoffs{
        .real_space       = 2.0,
        .reciprocal_space = 1.01,
    };

    libewald::TensorField<double, 3> positions(2);
    positions(1, 0) = 0.5 * std::numbers::pi;
    libewald::TensorField<double> charges(2);
    charges(0) = 1.0;
    charges(1) = -1.0;

    libewald::VerletNeighborList<> neighbors;
    neighbors.rebuild(cell, positions, cutoffs.real_space, 0.5, libewald::OpenMPExecutor{2});
    using Interpolation = libewald::DynamicBSplineInterpolation<double>;
    using FieldKernel   = libewald::FieldKernel<double, libewald::OpenMPExecutor, Interpolation>;
    const libewald::OpenMPExecutor executor(1);
    const std::vector<FieldKernel> kernels{FieldKernel(kernel)};
    const libewald::PreparedPlan   plan(cell, cutoffs, kernels, executor);
    auto                           workspace = plan.make_workspace(executor);
    libewald::TensorField<double>  filtered(2), direct(2);
    const libewald::CoulombPotentialKernel<>::zero_mode_context_type zero_mode_context;
    const libewald::AllPairsNeighborList                             all_pairs(positions.size());

    const std::array filtered_output{
        libewald::FieldOutput<double>{filtered.view(), zero_mode_context}};
    const std::array direct_output{libewald::FieldOutput<double>{direct.view(), zero_mode_context}};
    const libewald::EvaluationNeighbors filtered_neighbors{neighbors.view()};
    const libewald::EvaluationNeighbors all_neighbors{all_pairs};
    plan.evaluate_into(
        positions.view(), charges.view(), filtered_output, workspace, filtered_neighbors, executor);
    plan.evaluate_into(
        positions.view(), charges.view(), direct_output, workspace, all_neighbors, executor);

    REQUIRE(filtered(0) == Catch::Approx(direct(0)));
    REQUIRE(filtered(1) == Catch::Approx(direct(1)));
}

namespace
{
struct CountingPairKernel : libewald::CoulombPotentialKernel<>
{
    std::atomic<unsigned>* calls;
    explicit CountingPairKernel(std::atomic<unsigned>& count)
        : libewald::CoulombPotentialKernel<>(0.7), calls(&count)
    {
    }
    template <class Source>
    result_type evaluate_real_space(const coordinate_type& r, const Source& source) const noexcept
    {
        calls->fetch_add(1, std::memory_order_relaxed);
        return libewald::CoulombPotentialKernel<>::evaluate_real_space(r, source);
    }
};
struct CountPairs
{
    using value_type = unsigned;
    unsigned* counts;
    void      accumulate(std::size_t,
                         std::size_t,
                         const libewald::Tensor<double, 3>&,
                         const libewald::Tensor<double>&,
                         unsigned& count) const
    {
        ++count;
    }
    void store(std::size_t target, unsigned count) const { counts[target] = count; }
};
}  // namespace

TEST_CASE("Pair observers reuse one operator evaluation and store empty rows",
          "[neighbor_list][pairs]")
{
    using namespace libewald;
    const auto             cell = cubic_cell(10.0);
    TensorField<double, 3> positions(3);
    positions(1, 0)                                      = 1.0;
    positions(2, 0)                                      = 4.0;
    const double                        charge_storage[] = {2.0, 99.0, -3.0, 99.0, 1.0, 99.0};
    const TensorFieldView<const double> charges(charge_storage, 3, {2});
    double                              storage[] = {99.0, 99.0, 99.0, 99.0, 99.0, 99.0};
    const TensorFieldView<double>       output(storage, 3, {2});
    unsigned                            counts[] = {99, 99, 99};
    std::atomic<unsigned>               calls{0};
    const CountingPairKernel            kernel(calls);
    const OpenMPExecutor                executor(2);
    VerletNeighborList<double, OpenMPExecutor> neighbors;
    neighbors.rebuild(cell, positions, 1.1, 0.1, executor);
    evaluate_real_space_into(cell,
                             kernel,
                             1.1,
                             positions,
                             charges,
                             output,
                             neighbors.view(),
                             executor,
                             CountPairs{counts});
    REQUIRE(calls == 2);
    REQUIRE(counts[0] == 1);
    REQUIRE(counts[1] == 1);
    REQUIRE(counts[2] == 0);
    REQUIRE(output(2) == 0.0);
    Tensor<double, 3> r;
    r(0)                   = 1.;
    const double potential = kernel_test::real_space(CoulombPotentialKernel<>(0.7), r)();
    REQUIRE(output(0) == Catch::Approx(-3 * potential));
    REQUIRE(output(1) == Catch::Approx(2 * potential));
    for (std::size_t i = 0; i < 3; ++i) REQUIRE(storage[2 * i + 1] == 99.0);
    // The observer is optional, and the typed field-only path gives the same sum.
    calls = 0;
    evaluate_real_space_into(
        cell, kernel, 1.1, positions, charges, output, neighbors.view(), SerialExecutor{});
    REQUIRE(calls == 2);
    REQUIRE(output(0) == Catch::Approx(-3 * potential));
    REQUIRE(output(1) == Catch::Approx(2 * potential));
    REQUIRE(output(2) == 0.0);
}

TEST_CASE("Verlet images remain anchored across centered-cell boundaries", "[neighbor_list]")
{
    using namespace libewald;
    const SerialExecutor           executor;
    const CoulombPotentialKernel<> kernel(0.3);
    for (const bool skew : {false, true})
        for (const double sign : {-1., 1.})
            for (const bool wrapped : {false, true})
            {
                Tensor<double, 3, 3> lattice;
                lattice(0, 0) = lattice(1, 1) = lattice(2, 2) = 2.;
                if (skew) lattice(0, 1) = .6;
                const PeriodicCell     cell(lattice);
                TensorField<double, 3> positions(2);
                positions(0, 0) = sign * .99;
                TensorField<double> charges(2);
                charges(0) = 1.;
                charges(1) = -1.;
                VerletNeighborList<double, SerialExecutor> neighbors;
                neighbors.rebuild(cell, positions, 1.2, .2, executor);
                positions(0, 0) = sign * 1.01;
                if (wrapped)
                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        positions(0, axis) -= lattice(axis, 0);
                        positions(1, axis) += lattice(axis, 1);
                    }
                REQUIRE_FALSE(neighbors.needs_rebuild(cell, positions, 1.2, executor));
                const auto expected = test_support::real_space_reference(
                    cell, kernel, positions, charges, 1.2, AllPairsNeighborList(2));
                const auto actual = test_support::real_space_reference(
                    cell, kernel, positions, charges, 1.2, neighbors.view());
                for (std::size_t i = 0; i < 2; ++i)
                    CHECK(actual(i) == Catch::Approx(expected(i)).margin(1e-12));
            }
}

TEST_CASE("Prepared and direct real-space entry points reject invalid translation tables",
          "[neighbor_list][evaluation]")
{
    using namespace libewald;
    const auto                     cell = cubic_cell(6.);
    const SerialExecutor           executor;
    const CoulombPotentialKernel<> kernel(.8);
    TensorField<double, 3>         positions(2);
    positions(1, 0) = 1.;
    TensorField<double> charges(2), result(2);
    charges(0) = 1.;
    charges(1) = -1.;
    const std::vector<FieldKernel<double, SerialExecutor>> kernels{kernel};
    PreparedPlan           plan(cell, EwaldCutoffs<>{2., 2.5}, kernels, executor);
    auto                   work = plan.make_workspace(executor);
    const std::array       outputs{FieldOutput<double>{result.view(), {}}};
    const std::size_t      offsets[]{0, 1, 2}, sources[]{1, 0}, images[]{0, 0};
    const Tensor<float, 3> wrong_precision[1]{};
    const std::array       invalid{
        ExternalNeighborList(offsets, 1, sources, 1, images, 1, 2, wrong_precision, 1),
        ExternalNeighborList(offsets, 1, sources, 1, images, 1, 2, nullptr, 1, sizeof(double))};
    for (const auto& neighbors : invalid)
    {
        result(0) = result(1) = 17.;
        REQUIRE_THROWS_AS(
            evaluate_real_space_into(
                cell, kernel, 2., positions, charges, result.view(), neighbors, executor),
            std::invalid_argument);
        for (const auto stage : {EwaldStage::real_space, EwaldStage::complete})
        {
            REQUIRE_THROWS_AS(
                plan.evaluate_into(
                    positions.view(), charges.view(), outputs, work, neighbors, executor, stage),
                std::invalid_argument);
            CHECK(result(0) == 17.);
            CHECK(result(1) == 17.);
        }
    }
}
