#pragma once

/**
 * @file execution/algorithms.hpp
 * @brief Backend-specific collective operations built on an executor.
 *
 * These operations are separate from both scheduling and memory traits. Tasks
 * still contain the same numerical code on every backend; only allocation,
 * scatter, scans, and reductions vary with the execution policy.
 */

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <libewald/core/device.hpp>
#include <libewald/execution/memory.hpp>
#include <span>
#include <vector>

namespace libewald::detail
{
struct AddMeshValue
{
    template <class Real>
    LIBEWALD_HOST_DEVICE void operator()(Real& destination, Real value) const
    {
        destination += value;
    }
};

struct AtomicAddMeshValue
{
    template <class Real>
    LIBEWALD_HOST_DEVICE void operator()(Real& destination, Real value) const
    {
#if defined(__CUDA_ARCH__) || (defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__)
        atomicAdd(&destination, value);
#else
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
        if constexpr (requires { mesh.clear(i); })
            mesh.clear(i);
        else
        {
            mesh.real(i)      = 0;
            mesh.imaginary(i) = 0;
        }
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

template <class Executor>
struct ExecutionAlgorithms;

/** @brief Host implementations of scatter, scan, and movement checks. */
template <HostExecutionPolicy Executor>
struct ExecutionAlgorithms<Executor>
{
    using Memory = ExecutionMemory<Executor>;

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

    static std::size_t scan(const typename Memory::template Buffer<std::size_t>& counts,
                            typename Memory::template Buffer<std::size_t>&       offsets,
                            const Executor&)
    {
        offsets[0] = 0;
        for (std::size_t i = 0; i < counts.size(); ++i) offsets[i + 1] = offsets[i] + counts[i];
        return offsets.back();
    }

    struct MovementCheck
    {
        typename Memory::template Buffer<unsigned> flags;
        MovementCheck(std::size_t count, const Executor&) : flags(count) {}
    };

    static bool any_flag(MovementCheck& check, const Executor&)
    {
        return std::any_of(
            check.flags.begin(), check.flags.end(), [](unsigned flag) { return flag != 0; });
    }
};
}  // namespace libewald::detail
