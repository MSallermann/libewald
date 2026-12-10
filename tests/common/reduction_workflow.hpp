#pragma once

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/detail/execution_storage.hpp>
#include <libewald/ewald/direct.hpp>
#include <libewald/ewald/direct/reciprocal_space.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <vector>

#include "real_space_reference.hpp"
#include "reciprocal_reference.hpp"

namespace reduction_tests
{
// Check rejection at the API boundary, without instantiating executor bodies.
template <class Value>
struct ContractTask
{
    using value_type = Value;
    void accumulate(std::size_t, std::size_t, Value&) const {}
    void store(std::size_t, const Value&) const {}
};
struct MissingStore : ContractTask<libewald::Tensor<double>>
{
    void store(std::size_t, const value_type&) const = delete;
};
struct NonConstStore : ContractTask<libewald::Tensor<double>>
{
    void store(std::size_t, const value_type&) {}
};
struct WrongAccumulateResult : ContractTask<libewald::Tensor<double>>
{
    int accumulate(std::size_t, std::size_t, value_type&) const { return 0; }
};
struct RuntimeSizedValue
{
    using value_type = double;
    static std::size_t size;
    double*            data();
};
struct ReadOnlyValue
{
    using value_type                  = double;
    static constexpr std::size_t size = 1;
    const double*                data();
};
struct NoDefaultValue : libewald::Tensor<double>
{
    NoDefaultValue() = delete;
};
struct NonTrivialTask : ContractTask<libewald::Tensor<double>>
{
    ~NonTrivialTask() {}
};

template <class Executor, class Task>
concept AcceptsSumTask =
    requires(const Executor& executor, const Task& task) { executor.reduce_sum(1, 1, task); };

template <class... Invalid>
consteval bool rejects_invalid_tasks()
{
    return ((!libewald::SumReductionTask<Invalid> &&
             !AcceptsSumTask<libewald::SerialExecutor, Invalid> &&
             !AcceptsSumTask<libewald::OpenMPExecutor, Invalid>
#ifdef __CUDACC__
             && !AcceptsSumTask<libewald::CudaExecutor, Invalid>
#endif
             ) &&
            ...);
}
static_assert(libewald::SumReductionTask<ContractTask<libewald::Tensor<float, 2>>>);
static_assert(libewald::SumReductionTask<ContractTask<libewald::Tensor<double>>>);
static_assert(AcceptsSumTask<libewald::SerialExecutor, NonTrivialTask>);
static_assert(rejects_invalid_tasks<int,
                                    MissingStore,
                                    NonConstStore,
                                    WrongAccumulateResult,
                                    ContractTask<libewald::Tensor<int>>,
                                    ContractTask<RuntimeSizedValue>,
                                    ContractTask<ReadOnlyValue>,
                                    ContractTask<NoDefaultValue>>());
#ifdef __CUDACC__
static_assert(!AcceptsSumTask<libewald::CudaExecutor, NonTrivialTask>);
#endif

struct SumTask
{
    using value_type = libewald::Tensor<double, 2>;
    double*                   output;
    LIBEWALD_HOST_DEVICE void accumulate(std::size_t row, std::size_t term, value_type& value) const
    {
        value(0) += static_cast<double>(term + 1);
        value(1) += static_cast<double>((row + 1) * (term + 1));
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t row, const value_type& value) const
    {
        output[2 * row]     = value(0);
        output[2 * row + 1] = value(1);
    }
};

template <class Buffer, class Executor>
auto read(const Buffer& buffer, const Executor& executor)
{
    using Backend = libewald::detail::ExecutionStorage<Executor>;
    std::vector<typename Buffer::value_type> result(buffer.size());
    if constexpr (requires { buffer.download_async(std::span(result), executor); })
    {
        typename Backend::template HostBuffer<typename Buffer::value_type> host(buffer.size());
        buffer.download_async({host.data(), host.size()}, executor);
        executor.synchronize();
        std::copy_n(host.data(), host.size(), result.data());
    }
    else
        std::copy(buffer.begin(), buffer.end(), result.begin());
    return result;
}

template <libewald::SumExecutionPolicy Executor>
void check(const Executor& executor)
{
    using Backend = libewald::detail::ExecutionStorage<Executor>;
    auto sums     = Backend::upload(std::vector<double>(14, -123.0), executor);
    // Seven rows span several GPU warps; uneven term counts exercise lane tails.
    for (const std::size_t terms : {0, 1, 37, 1031})
    {
        executor.reduce_sum(7, terms, SumTask{sums.data()});
        const auto values = read(sums, executor);
        for (std::size_t row = 0; row < 7; ++row)
        {
            CHECK(values[2 * row] == static_cast<double>(terms * (terms + 1) / 2));
            CHECK(values[2 * row + 1] == static_cast<double>((row + 1) * terms * (terms + 1) / 2));
        }
    }
    executor.reduce_sum(0, 3, SumTask{nullptr});
    executor.synchronize();

    using Kernel = libewald::CoulombPotentialKernel<>;
    libewald::Tensor<double, 3, 3> lattice;
    for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = 4.0;
    const libewald::PeriodicCell cell(lattice);
    auto positions = Backend::upload(std::vector<double>{0, 0, 0, 1.1, 0.7, -0.3}, executor);
    auto sources   = Backend::upload(std::vector<double>{1, -1}, executor);
    auto results   = Backend::upload(std::vector<double>{123, 123}, executor);
    const libewald::TensorFieldView<const double, 3> p(positions.data(), 2);
    const libewald::TensorFieldView<const double>    s(sources.data(), 2);
    const libewald::TensorFieldView<double>          r(results.data(), 2);
    libewald::ReciprocalSpacePlan                    plan(cell, Kernel(0.7), 3.2, executor);
    libewald::EwaldWorkspace<Kernel, Executor>       workspace(plan.mode_count(), executor);
    libewald::EwaldWorkspace<Kernel, Executor>       empty;
    CHECK_THROWS_AS(plan.evaluate_into(p, s, r, empty, executor), std::invalid_argument);
    CHECK(read(results, executor)[0] == 123);
    plan.evaluate_into(p, s, r, workspace, executor);
    const auto                       values = read(results, executor);
    libewald::TensorField<double, 3> host_positions(2);
    host_positions(1, 0) = 1.1;
    host_positions(1, 1) = 0.7;
    host_positions(1, 2) = -0.3;
    libewald::TensorField<double> host_sources(2);
    host_sources(0) = 1;
    host_sources(1) = -1;
    const auto reference =
        test_support::reciprocal_reference(cell, Kernel(0.7), host_positions, host_sources, 3.2);
    for (std::size_t i = 0; i < 2; ++i)
        CHECK(values[i] == Catch::Approx(reference(i)).margin(1.e-12));
    CHECK_THROWS_AS(
        plan.evaluate_into(
            p, s, libewald::TensorFieldView<double>(results.data(), 1), workspace, executor),
        std::invalid_argument);
    for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = 8.0;
    const libewald::PeriodicCell larger_cell(lattice);
    plan.update_cell(larger_cell, executor);
    REQUIRE(plan.mode_count() > workspace.mode_capacity());
    CHECK_THROWS_AS(plan.evaluate_into(p, s, r, workspace, executor), std::invalid_argument);
    workspace.prepare(plan.mode_count(), executor);
    plan.evaluate_into(p, s, r, workspace, executor);
    const auto updated           = read(results, executor);
    const auto updated_reference = test_support::reciprocal_reference(
        larger_cell, Kernel(0.7), host_positions, host_sources, 3.2);
    for (std::size_t i = 0; i < 2; ++i)
        CHECK(updated[i] == Catch::Approx(updated_reference(i)).margin(1.e-12));
    // Below the first nonzero reciprocal vector, projection overwrites with zero.
    libewald::ReciprocalSpacePlan no_modes(cell, Kernel(0.7), 0.1, executor);
    CHECK(no_modes.mode_count() == 0);
    no_modes.evaluate_into(p, s, r, empty, executor);
    const auto zeros = read(results, executor);
    CHECK(zeros[0] == 0);
    CHECK(zeros[1] == 0);
    const libewald::TensorFieldView<const double, 3> no_positions(nullptr, 0);
    const libewald::TensorFieldView<const double>    no_sources(nullptr, 0);
    const libewald::TensorFieldView<double>          no_results(nullptr, 0);
    no_modes.evaluate_into(no_positions, no_sources, no_results, empty, executor);
    executor.synchronize();

    // Exercise the complete workflow with the very same call site on Serial,
    // OpenMP and CUDA. All host metadata must be checked before modifying output.
    const Kernel        kernel(0.7);
    libewald::EwaldPlan full_plan(
        cell,
        kernel,
        libewald::EwaldCutoffs<>{.real_space = 2.0, .reciprocal_space = 3.2},
        executor);
    libewald::EwaldWorkspace<Kernel, Executor> full_workspace;
    const Kernel::zero_mode_context_type       context;
    const libewald::AllPairsNeighborList       all_pairs(2);
    CHECK_THROWS_AS(
        libewald::evaluate_into(full_plan, p, s, r, context, full_workspace, all_pairs, executor),
        std::invalid_argument);
    CHECK(read(results, executor) == zeros);
    full_workspace.prepare(full_plan.reciprocal_vectors().size(), executor);
    CHECK_THROWS_AS(libewald::evaluate_into(full_plan,
                                            p,
                                            s,
                                            r,
                                            context,
                                            full_workspace,
                                            libewald::AllPairsNeighborList(1),
                                            executor),
                    std::invalid_argument);
    CHECK_THROWS_AS(libewald::evaluate_into(full_plan,
                                            p,
                                            s,
                                            libewald::TensorFieldView<double>(results.data(), 1),
                                            context,
                                            full_workspace,
                                            all_pairs,
                                            executor),
                    std::invalid_argument);
    CHECK(read(results, executor) == zeros);

    auto compare_full = [&](const auto& neighbors)
    {
        libewald::evaluate_into(full_plan, p, s, r, context, full_workspace, neighbors, executor);
        const auto actual = read(results, executor);
        const auto real   = test_support::real_space_reference(
            full_plan.cell(), kernel, host_positions, host_sources, 2.0, all_pairs);
        const auto reciprocal = test_support::reciprocal_reference(
            full_plan.cell(), kernel, host_positions, host_sources, 3.2);
        for (std::size_t i = 0; i < 2; ++i)
            CHECK(actual[i] ==
                  Catch::Approx(real(i) + reciprocal(i) - kernel.self()() * host_sources(i))
                      .margin(1.e-12));
    };
    compare_full(all_pairs);
    // Caller-owned CSR storage uses the same interface as built-in neighbors.
    auto offsets = Backend::upload(std::vector<std::size_t>{0, 2, 4}, executor);
    auto indices = Backend::upload(std::vector<std::size_t>{0, 1, 0, 1}, executor);
    const libewald::NeighborListView custom(offsets.data(), indices.data(), 2);
    compare_full(custom);
    full_plan.update_cell(larger_cell, executor);
    REQUIRE(full_plan.reciprocal_vectors().size() > full_workspace.mode_capacity());
    const auto previous = read(results, executor);
    CHECK_THROWS_AS(
        libewald::evaluate_into(full_plan, p, s, r, context, full_workspace, custom, executor),
        std::invalid_argument);
    CHECK(read(results, executor) == previous);
    full_workspace.prepare(full_plan.reciprocal_vectors().size(), executor);
    compare_full(custom);

    // With no nonzero modes or pairs in range, self correction still applies;
    // an empty particle field queues no writes and needs no particle scratch.
    libewald::EwaldPlan corrections_only(
        cell,
        kernel,
        libewald::EwaldCutoffs<>{.real_space = 0.5, .reciprocal_space = 0.1},
        executor);
    libewald::evaluate_into(corrections_only, p, s, r, context, empty, all_pairs, executor);
    const auto corrected = read(results, executor);
    for (std::size_t i = 0; i < 2; ++i)
        CHECK(corrected[i] == Catch::Approx(-kernel.self()() * host_sources(i)).margin(1.e-12));
    libewald::evaluate_into(corrections_only,
                            no_positions,
                            no_sources,
                            no_results,
                            context,
                            empty,
                            libewald::AllPairsNeighborList(0),
                            executor);
    executor.synchronize();
}
}  // namespace reduction_tests
