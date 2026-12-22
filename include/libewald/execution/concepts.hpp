#pragma once

/**
 * @file execution/concepts.hpp
 * @brief Contracts shared by all libewald execution policies.
 */

#include <concepts>
#include <cstddef>
#include <libewald/core/device.hpp>
#include <type_traits>

namespace libewald::execution
{

/**
 * @brief Define contributions and store results for independent tensor sums.
 *
 * For executor.reduce_sum(rows, terms, task), the mathematical operation is
 * @f[
 *   S_{i,c} = \sum_{j=0}^{\mathrm{terms}-1} A_{i,j,c},
 *   \qquad 0 \le i < \mathrm{rows},\quad 0 \le c < \mathrm{value\_type::size}.
 * @f]
 * Here A is the contribution computed by the task; it need not be stored in an
 * array. The callback arguments identify the indices and the running sum:
 * - row is i: the independent output whose sum is being computed.
 * - term is j: the contribution to include in that output's sum.
 * - value is a mutable tensor accumulator holding a partial sum for row.
 *
 * accumulate(row, term, value) implements value.data()[c] += A[row, term, c]
 * for each component c. store(row, value) receives the completed tensor S[row].
 * For example, row could identify a target particle and term a source particle.
 * Executors may split a row's terms across several zero-initialized accumulators
 * and combine them before calling store once for that row. An empty sum is zero;
 * floating-point addition order may differ between backends.
 *
 * Task::value_type must be default-initializable, with value_type{} representing
 * the zero tensor. It must expose a scalar value_type (float or double), a
 * positive compile-time size, and writable scalar data(). Both callbacks must
 * be const and return void.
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

/**
 * @brief Common CPU/GPU interface for indexed loop execution.
 *
 * for_each(count, callback) invokes callback(index) once for each index.
 * synchronize() waits for completion; synchronous executors implement a no-op.
 * Callbacks must be callable in the executor's execution space and must not throw.
 */
template <class Executor>
concept ExecutionPolicy = requires(const Executor& executor, std::size_t count) {
    { executor.for_each(count, libewald::execution::ExecutionProbe{}) } -> std::same_as<void>;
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
        {
            executor.reduce_sum(count, count, libewald::execution::SumTaskProbe{})
        } -> std::same_as<void>;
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
        {
            executor.for_each_worker(count, libewald::execution::WorkerExecutionProbe{})
        } -> std::same_as<void>;
    };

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

}  // namespace libewald::execution
// Preserve the established application-facing names.
namespace libewald
{
using execution::ExecutionPolicy;
using execution::HostExecutionPolicy;
using execution::SumExecutionPolicy;
using execution::SumReductionTask;
}  // namespace libewald
