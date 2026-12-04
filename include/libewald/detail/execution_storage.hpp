#pragma once

#include <algorithm>
#include <cstddef>
#include <libewald/execution.hpp>
#include <utility>
#include <vector>

namespace libewald::detail
{
// Only allocation, dispatch, and collective operations depend on the backend.
// Numerical tasks capture views by value and are shared between CPU and CUDA.
template <class Executor>
struct ExecutionStorage;

template <HostExecutionPolicy Executor>
struct ExecutionStorage<Executor>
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

    template <class T>
    static Buffer<T> upload(std::vector<T> values, const Executor&)
    {
        return values;
    }

    static void synchronize(const Executor& executor) { executor.synchronize(); }

    template <class Task>
    static void for_each(std::size_t count, const Task& task, const Executor& executor)
    {
        executor.for_each(count, task);
    }

    static std::size_t scan(const Buffer<std::size_t>& counts,
                            Buffer<std::size_t>&       offsets,
                            const Executor&)
    {
        offsets[0] = 0;
        for (std::size_t i = 0; i < counts.size(); ++i) offsets[i + 1] = offsets[i] + counts[i];
        return offsets.back();
    }

    struct MovementCheck
    {
        Buffer<unsigned> flags;
        MovementCheck(std::size_t count, const Executor&) : flags(count) {}
    };

    static bool any_flag(MovementCheck& check, const Executor&)
    {
        return std::any_of(
            check.flags.begin(), check.flags.end(), [](unsigned flag) { return flag != 0; });
    }
};
}  // namespace libewald::detail
