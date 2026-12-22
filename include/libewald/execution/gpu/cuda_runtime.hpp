#pragma once

/** @file execution/gpu/cuda_runtime.hpp
 * @brief Thin CUDA runtime bindings for the shared GPU implementation.
 */
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>
#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#endif
#include <libewald/execution/gpu/runtime.hpp>

namespace libewald::execution
{
/// @brief Compile-time API bindings; no state or dispatch is added to launches.
struct CudaRuntime
{
    using stream_type                           = cudaStream_t;
    static constexpr unsigned static_warp_width = 32;  // CUDA's architectural lane width.
#if defined(__CUDACC__) || defined(__HIPCC__)
    /// @brief Delegate preparation-time scans to the vendor collective library.
    template <class... Args>
    static auto inclusive_sum(Args&&... args)
    {
        return cub::DeviceScan::InclusiveSum(std::forward<Args>(args)...);
    }
    /// @brief Reduce movement flags using reusable caller-owned scratch.
    template <class... Args>
    static auto reduce_max(Args&&... args)
    {
        return cub::DeviceReduce::Max(std::forward<Args>(args)...);
    }
#endif
    static constexpr auto success            = cudaSuccess;
    static constexpr auto host_to_device     = cudaMemcpyHostToDevice;
    static constexpr auto device_to_host     = cudaMemcpyDeviceToHost;
    static constexpr auto max_grid_x         = cudaDevAttrMaxGridDimX;
    static constexpr auto host_portable      = cudaHostAllocPortable;
    static constexpr auto get_device         = cudaGetDevice;
    static constexpr auto set_device         = cudaSetDevice;
    static constexpr auto get_attribute      = cudaDeviceGetAttribute;
    static constexpr auto stream_flags       = cudaStreamGetFlags;
    static constexpr auto stream_synchronize = cudaStreamSynchronize;
    static constexpr auto last_error         = cudaGetLastError;
    static auto malloc(void** pointer, std::size_t bytes) { return cudaMalloc(pointer, bytes); }
    static constexpr auto free = cudaFree;
    static auto           malloc_async(void** pointer, std::size_t bytes, stream_type stream)
    {
        return cudaMallocAsync(pointer, bytes, stream);
    }
    static constexpr auto free_async   = cudaFreeAsync;
    static constexpr auto copy_async   = cudaMemcpyAsync;
    static constexpr auto memset_async = cudaMemsetAsync;
    static auto           host_alloc(void** pointer, std::size_t bytes, unsigned flags)
    {
        return cudaHostAlloc(pointer, bytes, flags);
    }
    static constexpr auto host_free = cudaFreeHost;

    /// @brief Turn vendor error codes into exceptions at the detecting operation.
    static void check(cudaError_t status)
    {
        if (status != success)
            throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
    }

    /// @brief Reject pageable spans rather than silently losing asynchronous transfer semantics.
    static void require_pinned(const void* pointer)
    {
        cudaPointerAttributes attributes{};
        const auto            status = cudaPointerGetAttributes(&attributes, pointer);
        if (status == cudaErrorInvalidValue)
            last_error();
        else
            check(status);
        if (status == cudaErrorInvalidValue || attributes.type != cudaMemoryTypeHost)
            throw std::invalid_argument("Asynchronous CUDA transfers require pinned host memory");
    }

    /// @brief Native warp/wave width, used to specialize reductions without device-side division.
    static unsigned warp_width(int /*device*/) { return 32; }
    // CUDA 12 permits 32764 bytes of kernel arguments; reserve alignment and
    // scalar-argument headroom before switching to indirect captures.
    static constexpr std::size_t inline_callback_limit = 32704;
};
}  // namespace libewald::execution
