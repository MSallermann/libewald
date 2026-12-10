#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <libewald/core/device.hpp>
#include <libewald/core/execution.hpp>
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
// Particles can touch the same mesh point. Atomic updates avoid clearing
// and merging a full private grid for every worker on every evaluation.
struct AtomicAddMeshValue
{
    template <class Real>
    LIBEWALD_HOST_DEVICE void operator()(Real& destination, Real value) const
    {
#ifdef __CUDA_ARCH__
        atomicAdd(&destination, value);
#else
        // The loop barrier orders clearing and FFT reads; only the addition
        // needs to be atomic. This also supports non-OpenMP host executors.
        static_assert(std::atomic_ref<Real>::required_alignment <= alignof(Real));
        std::atomic_ref<Real>(destination).fetch_add(value, std::memory_order_relaxed);
#endif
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

    // Clear once, then spread particles into the shared mesh. The loop boundary
    // ensures every zero is written before any particle starts accumulating.
    template <class Task, class View>
    static void scatter(std::size_t count, const Task& task, View output, const Executor& executor)
    {
        executor.for_each(output.size(), ClearMesh<View>{output});
        if (executor.concurrency() == 1)
            executor.for_each(count, ScatterMesh<Task, View, AddMeshValue>{task, output, {}});
        else
            executor.for_each(count, ScatterMesh<Task, View, AtomicAddMeshValue>{task, output, {}});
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
