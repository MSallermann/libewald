#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <libewald/core/execution.hpp>
#include <libewald/core/neighbor_list.hpp>
#include <libewald/ewald/direct.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <vector>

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

TEST_CASE("Common executor loops accept single-index callbacks", "[execution]")
{
    const auto check = [](const libewald::ExecutionPolicy auto& executor)
    {
        std::vector<std::size_t> values(97);
        executor.for_each(values.size(), [&](std::size_t index) { values[index] = index + 1; });
        executor.synchronize();
        for (std::size_t i = 0; i < values.size(); ++i) CHECK(values[i] == i + 1);
    };
    check(libewald::SerialExecutor{});
    check(libewald::OpenMPExecutor{2});
}

TEST_CASE("Executors visit every loop index exactly once", "[execution]")
{
    constexpr std::size_t count = 97;
    std::vector<int>      serial_visits(count);
    libewald::SerialExecutor{}.for_each_worker(count,
                                               [&](std::size_t index, std::size_t worker)
                                               {
                                                   REQUIRE(worker == 0);
                                                   ++serial_visits[index];
                                               });

    std::vector<int>               parallel_visits(count);
    std::vector<std::size_t>       workers(count);
    const libewald::OpenMPExecutor parallel(2);
    parallel.for_each_worker(count,
                             [&](std::size_t index, std::size_t worker)
                             {
                                 workers[index] = worker;
                                 ++parallel_visits[index];
                             });

    for (std::size_t index = 0; index < count; ++index)
    {
        REQUIRE(serial_visits[index] == 1);
        REQUIRE(parallel_visits[index] == 1);
        REQUIRE(workers[index] < parallel.concurrency());
    }
}

TEST_CASE("Prepared Ewald evaluation agrees between serial and OpenMP executors", "[execution]")
{
    const auto                               cell = cubic_cell(4.0);
    const libewald::CoulombPotentialKernel<> kernel(0.8);
    const libewald::OpenMPExecutor           parallel(2);
    const libewald::EwaldPlan                plan(cell,
                                                  kernel,
                                                  libewald::EwaldCutoffs<>{
                                                      .real_space       = 5.0,
                                                      .reciprocal_space = 6.0,
                                                  },
                                                  parallel);
    const libewald::CoulombPotentialKernel<>::zero_mode_context_type zero_mode_context;

    libewald::TensorField<double, 3> positions(3);
    positions(0, 0) = 0.2;
    positions(0, 1) = 0.4;
    positions(1, 0) = 1.1;
    positions(1, 2) = 0.7;
    positions(2, 0) = 2.3;
    positions(2, 1) = 1.5;
    libewald::TensorField<double> charges(3);
    charges(0) = 1.0;
    charges(1) = -0.4;
    charges(2) = -0.6;
    const libewald::AllPairsNeighborList all_pairs(positions.size());

    const libewald::SerialExecutor serial;
    const libewald::EwaldPlan      serial_plan(
        cell,
        kernel,
        libewald::EwaldCutoffs<>{plan.real_space_cutoff(), plan.reciprocal_space_cutoff()},
        serial);
    libewald::EwaldWorkspace<libewald::CoulombPotentialKernel<>, libewald::SerialExecutor>
                                  serial_workspace(plan.reciprocal_vectors().size(), serial);
    libewald::TensorField<double> serial_result(positions.size());
    libewald::evaluate_into(serial_plan,
                            positions,
                            charges,
                            serial_result.view(),
                            zero_mode_context,
                            serial_workspace,
                            all_pairs,
                            serial);

    libewald::EwaldWorkspace<libewald::CoulombPotentialKernel<>> parallel_workspace(
        plan.reciprocal_vectors().size(), parallel);
    libewald::TensorField<double> parallel_result(positions.size());
    libewald::evaluate_into(plan,
                            positions,
                            charges,
                            parallel_result.view(),
                            zero_mode_context,
                            parallel_workspace,
                            all_pairs,
                            parallel);

    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        REQUIRE(parallel_result(particle) ==
                Catch::Approx(serial_result(particle)).epsilon(2.0e-13));
    }

    libewald::EwaldWorkspace<libewald::CoulombPotentialKernel<>> small_workspace(0, parallel);
    REQUIRE_THROWS_AS(libewald::evaluate_into(plan,
                                              positions,
                                              charges,
                                              parallel_result.view(),
                                              zero_mode_context,
                                              small_workspace,
                                              all_pairs,
                                              parallel),
                      std::invalid_argument);
}

#include "../common/reduction_workflow.hpp"

TEST_CASE("Host reductions and prepared reciprocal sums share the execution contract",
          "[execution][reciprocal]")
{
    reduction_tests::check(libewald::SerialExecutor{});
    reduction_tests::check(libewald::OpenMPExecutor{2});
}
