#pragma once

/**
 * @file execution/gpu/algorithms.hpp
 * @brief GPU implementations of shared execution algorithms.
 */

#include <cstddef>
#include <libewald/execution/algorithms.hpp>
#include <libewald/execution/gpu/memory.hpp>

namespace libewald::execution
{
#if defined(__CUDACC__) || defined(__HIPCC__)
/** @brief GPU implementations of scatter, scans, and movement checks. */
template <class Runtime>
struct Algorithms<GpuExecutor<Runtime>>
{
    using Memory = libewald::execution::Memory<GpuExecutor<Runtime>>;
    template <class T>
    using Buffer = typename Memory::template Buffer<T>;

    static void synchronize(const GpuExecutor<Runtime>& executor) { executor.synchronize(); }

    template <class Task>
    static void for_each(std::size_t count, Task task, const GpuExecutor<Runtime>& executor)
    {
        executor.for_each(count, task);
    }

    template <class Task, class View>
    static void scatter(std::size_t                 count,
                        Task                        task,
                        View                        output,
                        const GpuExecutor<Runtime>& executor)
    {
        executor.for_each(output.size(), ClearMesh<View>{output});
        executor.for_each(count, ScatterMesh<Task, View, AtomicAddMeshValue>{task, output, {}});
    }

    static std::size_t scan(const Buffer<std::size_t>&  counts,
                            Buffer<std::size_t>&        offsets,
                            const GpuExecutor<Runtime>& executor)
    {
        const GpuDeviceScope<Runtime> scope(executor.device());
        // Inclusive counts land at offsets[1..N], with the initial offset zero.
        if (counts.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::length_error("GPU scan exceeds collective integer interface");
        if (offsets.size() != counts.size() + 1)
            throw std::invalid_argument("GPU scan needs N+1 output offsets");
        Runtime::check(
            Runtime::memset_async(offsets.data(), 0, sizeof(std::size_t), executor.stream()));
        if (counts.size() != 0)
        {
            std::size_t bytes = 0;
            Runtime::check(Runtime::inclusive_sum(nullptr,
                                                  bytes,
                                                  counts.data(),
                                                  offsets.data() + 1,
                                                  static_cast<int>(counts.size()),
                                                  executor.stream()));
            Buffer<std::byte> scratch(bytes, executor);
            Runtime::check(Runtime::inclusive_sum(scratch.data(),
                                                  bytes,
                                                  counts.data(),
                                                  offsets.data() + 1,
                                                  static_cast<int>(counts.size()),
                                                  executor.stream()));
            executor.synchronize();
        }
        std::size_t total = 0;
        // Only this scalar crosses to the host, to size the CSR allocation.
        Runtime::check(Runtime::copy_async(&total,
                                           offsets.data() + counts.size(),
                                           sizeof(total),
                                           Runtime::device_to_host,
                                           executor.stream()));
        executor.synchronize();
        return total;
    }

    struct MovementCheck
    {
        Buffer<unsigned>  flags;
        Buffer<unsigned>  result;
        Buffer<std::byte> scratch;
        MovementCheck(std::size_t count, const GpuExecutor<Runtime>& executor)
            : flags(count, executor), result(count == 0 ? 0 : 1, executor)
        {
            if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                throw std::length_error("GPU reduction exceeds collective integer interface");
            if (count != 0)
            {
                const GpuDeviceScope<Runtime> scope(executor.device());
                std::size_t                   bytes = 0;
                Runtime::check(Runtime::reduce_max(nullptr,
                                                   bytes,
                                                   flags.data(),
                                                   result.data(),
                                                   static_cast<int>(count),
                                                   executor.stream()));
                scratch = Buffer<std::byte>(bytes, executor);
            }
        }
    };

    static bool any_flag(MovementCheck& check, const GpuExecutor<Runtime>& executor)
    {
        if (check.flags.size() == 0) return false;
        const GpuDeviceScope<Runtime> scope(executor.device());
        auto                          bytes = check.scratch.size();
        Runtime::check(Runtime::reduce_max(check.scratch.data(),
                                           bytes,
                                           check.flags.data(),
                                           check.result.data(),
                                           static_cast<int>(check.flags.size()),
                                           executor.stream()));
        unsigned result = 0;
        // A host boolean is explicitly synchronous; only this scalar is copied.
        Runtime::check(Runtime::copy_async(&result,
                                           check.result.data(),
                                           sizeof(result),
                                           Runtime::device_to_host,
                                           executor.stream()));
        executor.synchronize();
        return result != 0;
    }
};
#endif
}  // namespace libewald::execution
