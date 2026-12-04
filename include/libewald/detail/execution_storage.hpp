#pragma once

#include <algorithm>
#include <cstddef>
#include <libewald/device.hpp>
#include <libewald/execution.hpp>
#include <span>
#include <utility>
#include <vector>

namespace libewald::detail
{
// Shared task envelopes keep stencil arithmetic independent of scatter policy.
struct AddMeshValue
{
    template <class Real>
    LIBEWALD_HOST_DEVICE void operator()(Real& destination, Real value) const
    {
        destination += value;
    }
};
template <class View>
struct ClearMesh
{
    View                      mesh;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t i) const
    {
        mesh.real(i)      = 0;
        mesh.imaginary(i) = 0;
    }
};
template <class Task, class View, class Add>
struct ScatterMesh
{
    Task                      task;
    View                      mesh;
    Add                       add;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t i) const { task(i, mesh, add); }
};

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

    // Host scattering uses one private mesh per worker, then merges grids.
    // The CUDA specialization uses atomics and requires no private meshes.
    static std::size_t scatter_workers(const Executor& executor) { return executor.concurrency(); }
    template <class Task, class View>
    static void scatter(std::size_t           count,
                        const Task&           task,
                        View                  output,
                        std::span<const View> partials,
                        const Executor&       executor)
    {
        const auto workers = executor.concurrency();
        executor.for_each(workers,
                          [&](std::size_t worker)
                          {
                              auto mesh = partials[worker];
                              for (std::size_t i = 0; i < mesh.size(); ++i)
                                  ClearMesh<View>{mesh}(i);
                              for (std::size_t p = count * worker / workers;
                                   p < count * (worker + 1) / workers;
                                   ++p)
                                  task(p, mesh, AddMeshValue{});
                          });
        executor.for_each(output.size(),
                          [&](std::size_t i)
                          {
                              typename View::value_type value{};
                              for (std::size_t worker = 0; worker < workers; ++worker)
                                  value += partials[worker].real(i);
                              output.real(i)      = value;
                              output.imaginary(i) = 0;
                          });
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
