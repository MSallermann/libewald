#pragma once

/** @file ewald/mesh/prepare.hpp
 * @brief Executor-resident preparation of independent reciprocal operators.
 */
#include <exception>
#include <libewald/execution/memory.hpp>
#include <mutex>

namespace libewald::mesh
{
/** @brief Prepare independent modes on the supplied executor and wait for completion.
 * Exceptions from custom kernels are rethrown on the calling thread, rather
 * than escaping an OpenMP region. All workers finish before storage is released.
 */
template <class Executor, class Callback>
void prepare_modes(std::size_t count, const Executor& executor, const Callback& callback)
{
    if constexpr (HostExecutionPolicy<Executor>)
    {
        std::exception_ptr error;
        std::mutex         mutex;
        executor.for_each(count,
                          [&](std::size_t index)
                          {
                              try
                              {
                                  callback(index);
                              }
                              catch (...)
                              {
                                  std::lock_guard lock(mutex);
                                  if (!error) error = std::current_exception();
                              }
                          });
        if (error) std::rethrow_exception(error);
    }
    else
    {
        executor.for_each(count, callback);
        executor.synchronize();
    }
}

/** @brief Allocate maps on the executor, retaining support for non-default-constructible maps. */
template <class Operator, class Executor, class Seed>
auto allocate_prepared_modes(std::size_t count, const Executor& executor, const Seed& seed)
{
    using Memory = libewald::execution::Memory<Executor>;
    if constexpr (std::default_initializable<Operator>)
        return Memory::template allocate<Operator>(count, executor);
    else
        return Memory::upload(
            count ? std::vector<Operator>(count, seed()) : std::vector<Operator>{}, executor);
}
}  // namespace libewald::mesh
