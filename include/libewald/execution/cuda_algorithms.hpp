#pragma once

/**
 * @file execution/cuda_algorithms.hpp
 * @brief CUDA implementations of shared execution algorithms.
 */

#include <cuda_runtime.h>

#include <cstddef>
#if defined(__CUDACC__)
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#endif
#include <libewald/execution/algorithms.hpp>
#include <libewald/execution/cuda_executor.hpp>
#include <libewald/execution/cuda_memory.hpp>

namespace libewald::detail
{
#if defined(__CUDACC__)
/** @brief CUDA implementations of scatter, scans, and movement checks. */
template <>
struct ExecutionAlgorithms<CudaExecutor>
{
    using Memory = ExecutionMemory<CudaExecutor>;
    template <class T>
    using Buffer = typename Memory::template Buffer<T>;

    static void synchronize(const CudaExecutor& executor) { executor.synchronize(); }

    template <class Task>
    static void for_each(std::size_t count, Task task, const CudaExecutor& executor)
    {
        executor.for_each(count, task);
    }

    template <class Task, class View>
    static void scatter(std::size_t count, Task task, View output, const CudaExecutor& executor)
    {
        executor.for_each(output.size(), ClearMesh<View>{output});
        executor.for_each(count, ScatterMesh<Task, View, AtomicAddMeshValue>{task, output, {}});
    }

    static std::size_t scan(const Buffer<std::size_t>& counts,
                            Buffer<std::size_t>&       offsets,
                            const CudaExecutor&        executor)
    {
        const CudaDeviceScope scope(executor.device());
        // Inclusive counts land at offsets[1..N], with the initial offset zero.
        check_cuda(cudaMemsetAsync(offsets.data(), 0, sizeof(std::size_t), executor.stream()));
        if (counts.size() != 0)
        {
            std::size_t bytes = 0;
            check_cuda(cub::DeviceScan::InclusiveSum(nullptr,
                                                     bytes,
                                                     counts.data(),
                                                     offsets.data() + 1,
                                                     static_cast<int>(counts.size()),
                                                     executor.stream()));
            Buffer<std::byte> scratch(bytes, executor);
            check_cuda(cub::DeviceScan::InclusiveSum(scratch.data(),
                                                     bytes,
                                                     counts.data(),
                                                     offsets.data() + 1,
                                                     static_cast<int>(counts.size()),
                                                     executor.stream()));
            executor.synchronize();
        }
        std::size_t total = 0;
        // Only this scalar crosses to the host, to size the CSR allocation.
        check_cuda(cudaMemcpyAsync(&total,
                                   offsets.data() + counts.size(),
                                   sizeof(total),
                                   cudaMemcpyDeviceToHost,
                                   executor.stream()));
        executor.synchronize();
        return total;
    }

    struct MovementCheck
    {
        Buffer<unsigned>  flags;
        Buffer<unsigned>  result;
        Buffer<std::byte> scratch;
        MovementCheck(std::size_t count, const CudaExecutor& executor)
            : flags(count, executor), result(count == 0 ? 0 : 1, executor)
        {
            if (count != 0)
            {
                const CudaDeviceScope scope(executor.device());
                std::size_t           bytes = 0;
                check_cuda(cub::DeviceReduce::Max(nullptr,
                                                  bytes,
                                                  flags.data(),
                                                  result.data(),
                                                  static_cast<int>(count),
                                                  executor.stream()));
                scratch = Buffer<std::byte>(bytes, executor);
            }
        }
    };

    static bool any_flag(MovementCheck& check, const CudaExecutor& executor)
    {
        if (check.flags.size() == 0) return false;
        const CudaDeviceScope scope(executor.device());
        auto                  bytes = check.scratch.size();
        check_cuda(cub::DeviceReduce::Max(check.scratch.data(),
                                          bytes,
                                          check.flags.data(),
                                          check.result.data(),
                                          static_cast<int>(check.flags.size()),
                                          executor.stream()));
        unsigned result = 0;
        // A host boolean is explicitly synchronous; only this scalar is copied.
        check_cuda(cudaMemcpyAsync(&result,
                                   check.result.data(),
                                   sizeof(result),
                                   cudaMemcpyDeviceToHost,
                                   executor.stream()));
        executor.synchronize();
        return result != 0;
    }
};
#endif
}  // namespace libewald::detail
