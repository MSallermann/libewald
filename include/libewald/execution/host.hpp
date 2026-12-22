#pragma once

/**
 * @file execution/host.hpp
 * @brief Serial and OpenMP execution policies.
 */

#include <cassert>
#include <libewald/execution/concepts.hpp>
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

namespace libewald::execution
{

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

/** @brief Execute indexed callbacks sequentially. */
class SerialExecutor
{
   public:
    /// @brief Reduce each row using a private accumulator, then call task.store().
    template <SumReductionTask Task>
    void reduce_sum(std::size_t rows, std::size_t terms, const Task& task) const
    {
        libewald::execution::host_reduce_sum(*this, rows, terms, task);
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
        libewald::execution::host_reduce_sum(*this, rows, terms, task);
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

}  // namespace libewald::execution
// Preserve the established application-facing names.
namespace libewald
{
using execution::OpenMPExecutor;
using execution::SerialExecutor;
}  // namespace libewald
