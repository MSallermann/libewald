#pragma once

/**
 * @file execution/memory.hpp
 * @brief Executor-specific buffers, captures, and transfers.
 *
 * Memory is selected from the executor type at compile time. Scheduling and
 * synchronization remain the responsibility of the executor itself; this
 * adapter only describes the storage visible to numerical tasks.
 */

#include <cstddef>
#include <libewald/execution/concepts.hpp>
#include <vector>

namespace libewald::detail
{
template <class Executor>
struct ExecutionMemory;

/** @brief Host memory model shared by serial and OpenMP executors. */
template <HostExecutionPolicy Executor>
struct ExecutionMemory<Executor>
{
    template <class T>
    using Capture = const T&;

    template <class T>
    using Buffer = std::vector<T>;

    template <class T>
    using HostBuffer = std::vector<T>;

    template <class T>
    static Buffer<T> allocate(std::size_t count, const Executor&)
    {
        return Buffer<T>(count);
    }

    template <class T>
    static void validate(const Buffer<T>&, const Executor&)
    {
    }

    /**
     * @brief Materialize an executor-owned host buffer.
     *
     * Passing an rvalue transfers its vector storage. Passing an lvalue copies
     * its elements, which keeps the caller's host vector independent from the
     * buffer retained by the prepared execution object.
     */
    template <class T>
    static Buffer<T> upload(std::vector<T> values, const Executor&)
    {
        return values;
    }
};
}  // namespace libewald::detail
