#pragma once

/**
 * @file execution.hpp
 * @brief Callback-based serial and OpenMP loop execution.
 */

#include <cassert>
#include <concepts>
#include <cstddef>
#include <libewald/device.hpp>
#include <limits>
#include <stdexcept>
#include <type_traits>

#ifdef _OPENMP
// Only these two stable OpenMP runtime entry points are needed here. Declaring
// them directly keeps this public C++ header independent of vendor omp.h
// versions, which can otherwise conflict when consumers use Clang with a GCC
// standard library installation.
extern "C" int omp_get_max_threads();
extern "C" int omp_get_thread_num();
#endif

namespace libewald
{
/**
 * @brief Task that accumulates and stores independent fixed-size tensor sums.
 *
 * value_type must be default-initializable and expose a scalar value_type
 * (float or double), a positive compile-time size, and writable scalar data().
 * accumulate(row, term, value) adds one contribution; store(row, value) receives
 * the completed sum. Both methods must be const and return void.
 *
 * Semantically, value_type{} must be the additive identity and data() must
 * address size contiguous scalars. Callbacks must not throw and must be callable
 * in the executor's execution space. These requirements cannot be checked by
 * the concept. CUDA additionally requires a trivially copyable task.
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

template <class Executor, SumReductionTask Task>
void host_reduce_sum(const Executor& executor,
                     std::size_t     rows,
                     std::size_t     terms,
                     const Task&     task)
{
    if (rows == 0) return;
    executor.for_each(rows,
                      [&](std::size_t row)
                      {
                          typename Task::value_type value{};
                          for (std::size_t term = 0; term < terms; ++term)
                              task.accumulate(row, term, value);
                          task.store(row, value);
                      });
}
}  // namespace detail

/**
 * @brief Common CPU/CUDA interface for indexed loop execution.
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
 * backend: host workers use local values; CUDA lanes cooperate in a warp.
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
 * in [0, concurrency()). This capability is used by CPU PME scatter operations;
 * shared real-space, reciprocal-space, and neighbor tasks do not use worker IDs.
 */
template <class Executor>
concept HostExecutionPolicy =
    ExecutionPolicy<Executor> && requires(const Executor& executor, std::size_t count) {
        { executor.concurrency() } noexcept -> std::same_as<std::size_t>;
        { executor.for_each_worker(count, detail::WorkerExecutionProbe{}) } -> std::same_as<void>;
    };

/** @brief Execute indexed callbacks sequentially. */
class SerialExecutor
{
   public:
    /// @brief Reduce each row using a private accumulator, then call task.store().
    template <SumReductionTask Task>
    void reduce_sum(std::size_t rows, std::size_t terms, const Task& task) const
    {
        detail::host_reduce_sum(*this, rows, terms, task);
    }
    /// @brief Return the single available worker.
    [[nodiscard]] constexpr std::size_t concurrency() const noexcept { return 1; }

    /// @brief No-op: serial work completes before for_each() returns.
    void synchronize() const noexcept {}

    /// @brief Invoke callback(index) once per index; completes before returning.
    template <class Callback>
    void for_each(std::size_t count, const Callback& callback) const
    {
        for_each_worker(count, [&](std::size_t index, std::size_t) { callback(index); });
    }

    /**
     * @brief Invoke ``callback(index, 0)`` for every index below ``count``.
     */
    template <class Callback>
    void for_each_worker(std::size_t count, const Callback& callback) const
    {
        for (std::size_t index = 0; index < count; ++index)
        {
            callback(index, 0);
        }
    }
};

/**
 * @brief Execute indexed callbacks with an OpenMP parallel loop.
 *
 * A requested thread count of zero uses the OpenMP runtime maximum. When the
 * library is built without OpenMP support, this executor behaves serially.
 */
class OpenMPExecutor
{
   public:
    /// @brief Distribute rows across workers, each with a private accumulator.
    template <SumReductionTask Task>
    void reduce_sum(std::size_t rows, std::size_t terms, const Task& task) const
    {
        detail::host_reduce_sum(*this, rows, terms, task);
    }
    /// @brief No-op: the parallel loop completes before for_each() returns.
    void synchronize() const noexcept {}

    /// @brief Invoke callback(index) once per index; completes before returning.
    template <class Callback>
    void for_each(std::size_t count, const Callback& callback) const
    {
        for_each_worker(count, [&](std::size_t index, std::size_t) { callback(index); });
    }

    /**
     * @brief Construct an OpenMP executor.
     * @param thread_count Requested number of threads, or zero for the runtime maximum.
     * @throws std::invalid_argument If the requested count exceeds OpenMP's ``int`` limit.
     */
    explicit OpenMPExecutor(std::size_t thread_count = 0) : thread_count_(thread_count)
    {
        if (thread_count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            throw std::invalid_argument("OpenMP thread count exceeds int");
        }
    }

    /// @brief Return the maximum number of workers used by this executor.
    [[nodiscard]] std::size_t concurrency() const noexcept
    {
#ifdef _OPENMP
        if (thread_count_ == 0)
        {
            return static_cast<std::size_t>(omp_get_max_threads());
        }
        return thread_count_;
#else
        return 1;
#endif
    }

    /**
     * @brief Invoke a callback for every index using static OpenMP scheduling.
     */
    template <class Callback>
    void for_each_worker(std::size_t count, const Callback& callback) const
    {
#ifdef _OPENMP
        const int thread_count = static_cast<int>(concurrency());
#pragma omp parallel for schedule(static) num_threads(thread_count)
        for (std::size_t index = 0; index < count; ++index)
        {
            const auto worker = static_cast<std::size_t>(omp_get_thread_num());
            assert(worker < static_cast<std::size_t>(thread_count));
            callback(index, worker);
        }
#else
        SerialExecutor{}.for_each_worker(count, callback);
#endif
    }

   private:
    std::size_t thread_count_;
};

static_assert(HostExecutionPolicy<SerialExecutor>);
static_assert(HostExecutionPolicy<OpenMPExecutor>);
static_assert(SumExecutionPolicy<SerialExecutor>);
static_assert(SumExecutionPolicy<OpenMPExecutor>);

}  // namespace libewald
