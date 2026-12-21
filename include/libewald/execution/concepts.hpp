#pragma once

/**
 * @file execution/concepts.hpp
 * @brief Contracts shared by all libewald execution policies.
 */

#include <concepts>
#include <cstddef>
#include <libewald/core/device.hpp>
#include <type_traits>

namespace libewald
{

/**
 * @brief Task that accumulates and stores independent fixed-size tensor sums.
 *
 * value_type must be default-initializable and expose a scalar value_type
 * (float or double), a positive compile-time size, and writable scalar data().
 * accumulate(row, term, value) adds one contribution; store(row, value) receives
 * the completed sum. Both methods must be const and return void.
 */
template <class Task>
concept SumReductionTask =
    requires { typename Task::value_type; } &&
    std::default_initializable<typename Task::value_type> &&
    requires(const Task&                      task,
             typename Task::value_type&       value,
             const typename Task::value_type& result,
             std::size_t                      row,
             std::size_t                      term) {
        typename Task::value_type::value_type;
        requires(std::same_as<typename Task::value_type::value_type, float> ||
                 std::same_as<typename Task::value_type::value_type, double>);
        typename std::integral_constant<std::size_t, Task::value_type::size>;
        requires(Task::value_type::size > 0);
        { value.data() } -> std::same_as<typename Task::value_type::value_type*>;
        { task.accumulate(row, term, value) } -> std::same_as<void>;
        { task.store(row, result) } -> std::same_as<void>;
    };

namespace detail
{
/// @brief Common single-index callback probe, callable on either processor.
struct ExecutionProbe
{
    LIBEWALD_HOST_DEVICE void operator()(std::size_t) const noexcept {}
};

/// @brief Probe callback used to check the executor interface.
struct WorkerExecutionProbe
{
    void operator()(std::size_t index, std::size_t worker) const noexcept
    {
        static_cast<void>(index);
        static_cast<void>(worker);
    }
};

// Small scalar-array probe keeps the executor contract independent of Tensor.
struct SumValueProbe
{
    using value_type                   = double;
    static constexpr std::size_t size  = 1;
    double                       value = 0;
    LIBEWALD_HOST_DEVICE double* data() { return &value; }
};
struct SumTaskProbe
{
    using value_type = SumValueProbe;
    LIBEWALD_HOST_DEVICE void accumulate(std::size_t, std::size_t, value_type&) const {}
    LIBEWALD_HOST_DEVICE void store(std::size_t, const value_type&) const {}
};
}  // namespace detail

/**
 * @brief Common CPU/GPU interface for indexed loop execution.
 *
 * for_each(count, callback) invokes callback(index) once for each index.
 * synchronize() waits for completion; synchronous executors implement a no-op.
 * Callbacks must be callable in the executor's execution space and must not throw.
 */
template <class Executor>
concept ExecutionPolicy = requires(const Executor& executor, std::size_t count) {
    { executor.for_each(count, detail::ExecutionProbe{}) } -> std::same_as<void>;
    { executor.synchronize() } -> std::same_as<void>;
};

/**
 * @brief Executor supporting independent sums of fixed-size scalar arrays.
 *
 * reduce_sum(rows, terms, task) computes one sum per row for a SumReductionTask.
 * Empty sums store zero. Callbacks obey the
 * same memory/lifetime rules as for_each(). Accumulator storage belongs to the
 * backend: host workers use local values; GPU lanes cooperate in a warp/wave.
 * Floating-point addition order may differ between backends.
 */
template <class Executor>
concept SumExecutionPolicy =
    ExecutionPolicy<Executor> && requires(const Executor& executor, std::size_t count) {
        { executor.reduce_sum(count, count, detail::SumTaskProbe{}) } -> std::same_as<void>;
    };

/**
 * @brief Additional synchronous host execution capability for per-worker scratch.
 *
 * for_each_worker invokes callback(index, worker), with a stable worker index
 * in [0, concurrency()). Shared real-space, reciprocal-space, mesh and neighbor
 * tasks do not use worker IDs.
 */
template <class Executor>
concept HostExecutionPolicy =
    ExecutionPolicy<Executor> && requires(const Executor& executor, std::size_t count) {
        { executor.concurrency() } noexcept -> std::same_as<std::size_t>;
        { executor.for_each_worker(count, detail::WorkerExecutionProbe{}) } -> std::same_as<void>;
    };

namespace detail
{
/** @brief Specialize cooperative numerical tasks for an executor's native width.
 * This optional scheduling hint does not extend the execution-policy contract.
 * Executors without it receive one partition, which is correct for arbitrary
 * sum implementations. GPU executors provide a compile-time width selected
 * from their device properties, avoiding a fixed CUDA lane count in kernels.
 */
template <class Executor, class Callback>
void dispatch_sum_partitions(const Executor& executor, Callback&& callback)
{
    if constexpr (requires { executor.dispatch_reduction_width(callback); })
        executor.dispatch_reduction_width(callback);
    else
        callback(std::integral_constant<std::size_t, 1>{});
}
}  // namespace detail
}  // namespace libewald
