#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/core/neighbor_list.hpp>
#include <libewald/ewald/direct.hpp>
#include <libewald/ewald/summation/real_space.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <numbers>
#include <vector>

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

class TwoParticleNeighbors
{
   public:
    [[nodiscard]] std::size_t particle_count() const noexcept { return 2; }

    [[nodiscard]] std::span<const std::size_t> neighbors(std::size_t target) const noexcept
    {
        return target == 0 ? std::span<const std::size_t>(first_)
                           : std::span<const std::size_t>(second_);
    }

   private:
    const std::array<std::size_t, 1> first_{1};
    const std::array<std::size_t, 1> second_{0};
};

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

    const TwoParticleNeighbors neighbors;
    const auto                 filtered =
        test_support::real_space_reference(cell, kernel, positions, charges, 1.1, neighbors);
    const auto direct = test_support::real_space_reference(
        cell, kernel, positions, charges, 1.1, libewald::AllPairsNeighborList(positions.size()));

    REQUIRE(filtered(0) == Catch::Approx(direct(0)));
    REQUIRE(filtered(1) == Catch::Approx(direct(1)));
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
    REQUIRE(neighbors.neighbors(0).size() == 1);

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
    const libewald::SerialExecutor executor;
    libewald::EwaldPlan            plan(cell, kernel, cutoffs, executor);
    libewald::EwaldWorkspace<libewald::CoulombPotentialKernel<>, libewald::SerialExecutor>
        workspace(plan.reciprocal_vectors().size(), libewald::SerialExecutor{});
    libewald::TensorField<double>                                    filtered(2);
    libewald::TensorField<double>                                    direct(2);
    const libewald::CoulombPotentialKernel<>::zero_mode_context_type zero_mode_context;
    const libewald::AllPairsNeighborList                             all_pairs(positions.size());

    libewald::evaluate_into(plan,
                            positions,
                            charges,
                            filtered.view(),
                            zero_mode_context,
                            workspace,
                            neighbors,
                            libewald::SerialExecutor{});
    libewald::evaluate_into(plan,
                            positions,
                            charges,
                            direct.view(),
                            zero_mode_context,
                            workspace,
                            all_pairs,
                            libewald::SerialExecutor{});

    REQUIRE(filtered(0) == Catch::Approx(direct(0)));
    REQUIRE(filtered(1) == Catch::Approx(direct(1)));
}

#include "../common/neighbor_workflow.hpp"

TEST_CASE("Prepared real-space workflow uses the selected host executor", "[neighbor_list]")
{
    neighbor_tests::check_workflow<float>(libewald::OpenMPExecutor{2});
    neighbor_tests::check_workflow<double>(libewald::OpenMPExecutor{2});
    neighbor_tests::check_workflow<double>(libewald::SerialExecutor{});
}
