#pragma once

/**
 * @file execution.hpp
 * @brief Callback-based serial and OpenMP loop execution.
 */

#include <cassert>
#include <concepts>
#include <cstddef>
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
/// @brief Probe callback used to check the executor interface.
struct ExecutionProbe
{
    void operator()(std::size_t index, std::size_t worker) const noexcept
    {
        static_cast<void>(index);
        static_cast<void>(worker);
    }
};
}  // namespace detail

/**
 * @brief Compile-time interface for indexed loop executors.
 *
 * The callback receives the loop index and a stable worker index in
 * ``[0, concurrency())``. Callbacks must not throw from a parallel region.
 */
template <class Executor>
concept ExecutionPolicy = requires(const Executor& executor, std::size_t count) {
    { executor.concurrency() } noexcept -> std::same_as<std::size_t>;
    executor.for_each(count, detail::ExecutionProbe{});
};

/** @brief Execute indexed callbacks sequentially. */
class SerialExecutor
{
   public:
    /// @brief Return the single available worker.
    [[nodiscard]] constexpr std::size_t concurrency() const noexcept { return 1; }

    /**
     * @brief Invoke ``callback(index, 0)`` for every index below ``count``.
     */
    template <class Callback>
    void for_each(std::size_t count, const Callback& callback) const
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
    void for_each(std::size_t count, const Callback& callback) const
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
        SerialExecutor{}.for_each(count, callback);
#endif
    }

   private:
    std::size_t thread_count_;
};

static_assert(ExecutionPolicy<SerialExecutor>);
static_assert(ExecutionPolicy<OpenMPExecutor>);

}  // namespace libewald
