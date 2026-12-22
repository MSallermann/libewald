#pragma once

/** @file execution/cuda_executor.hpp
 * @brief Cuda execution policy using the shared, statically bound GPU implementation.
 */
#include <libewald/execution/gpu/cuda_runtime.hpp>
#include <libewald/execution/gpu/executor.hpp>

namespace libewald::execution
{
/// @brief Indexed execution and native-width reductions on a borrowed Cuda stream.
/// Selects/restores its device; queued work and the stream must outlive submission.
using CudaExecutor = libewald::execution::GpuExecutor<libewald::execution::CudaRuntime>;

// Retain the existing internal entry points used by the C bridge and tests.
inline void check_cuda(cudaError_t status) { CudaRuntime::check(status); }
using CudaDeviceScope = GpuDeviceScope<CudaRuntime>;
inline void free_cuda_allocation(void* pointer, int device) noexcept
{
    free_gpu_allocation<CudaRuntime>(pointer, device);
}
inline void require_pinned_host_memory(const void* pointer)
{
    CudaRuntime::require_pinned(pointer);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
static_assert(ExecutionPolicy<CudaExecutor>);
static_assert(SumExecutionPolicy<CudaExecutor>);
static_assert(!HostExecutionPolicy<CudaExecutor>);
#endif
}  // namespace libewald::execution
// Preserve the established application-facing names.
namespace libewald
{
using execution::CudaExecutor;
}  // namespace libewald
