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
 * @brief Additional synchronous host execution capability for per-worker scratch.
 *
 * for_each_worker invokes callback(index, worker), with a stable worker index
 * in [0, concurrency()). This capability is used by CPU direct/PME algorithms;
 * it is not required by the shared real-space or neighbor-list implementation.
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

}  // namespace libewald
