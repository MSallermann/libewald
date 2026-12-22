#pragma once

/** @file execution/gpu/hip_runtime.hpp
 * @brief Thin HIP runtime bindings for the shared GPU implementation.
 */
#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>
#if defined(__CUDACC__) || defined(__HIPCC__)
#include <hipcub/device/device_reduce.hpp>
#include <hipcub/device/device_scan.hpp>
#endif
#include <libewald/execution/gpu/runtime.hpp>

namespace libewald::execution
{
/// @brief Compile-time API bindings; no state or dispatch is added to launches.
struct HipRuntime
{
    using stream_type = hipStream_t;
#if defined(__HIP_PLATFORM_NVIDIA__)
    static constexpr unsigned static_warp_width = 32;
#else
    static constexpr unsigned static_warp_width = 0;  // Select from the AMD device properties.
#endif
#if defined(__CUDACC__) || defined(__HIPCC__)
    /// @brief Delegate preparation-time scans to the vendor collective library.
    template <class... Args>
    static auto inclusive_sum(Args&&... args)
    {
        return hipcub::DeviceScan::InclusiveSum(std::forward<Args>(args)...);
    }
    /// @brief Reduce movement flags using reusable caller-owned scratch.
    template <class... Args>
    static auto reduce_max(Args&&... args)
    {
        return hipcub::DeviceReduce::Max(std::forward<Args>(args)...);
    }
#endif
    static constexpr auto success            = hipSuccess;
    static constexpr auto host_to_device     = hipMemcpyHostToDevice;
    static constexpr auto device_to_host     = hipMemcpyDeviceToHost;
    static constexpr auto max_grid_x         = hipDeviceAttributeMaxGridDimX;
    static constexpr auto host_portable      = hipHostMallocPortable;
    static constexpr auto get_device         = hipGetDevice;
    static constexpr auto set_device         = hipSetDevice;
    static constexpr auto get_attribute      = hipDeviceGetAttribute;
    static constexpr auto stream_flags       = hipStreamGetFlags;
    static constexpr auto stream_synchronize = hipStreamSynchronize;
    static constexpr auto last_error         = hipGetLastError;
    static auto malloc(void** pointer, std::size_t bytes) { return hipMalloc(pointer, bytes); }
    static constexpr auto free = hipFree;
    static auto           malloc_async(void** pointer, std::size_t bytes, stream_type stream)
    {
        return hipMallocAsync(pointer, bytes, stream);
    }
    static constexpr auto free_async   = hipFreeAsync;
    static constexpr auto copy_async   = hipMemcpyAsync;
    static constexpr auto memset_async = hipMemsetAsync;
    static auto           host_alloc(void** pointer, std::size_t bytes, unsigned flags)
    {
        return hipHostMalloc(pointer, bytes, flags);
    }
    static constexpr auto host_free = hipHostFree;

    /// @brief Turn vendor error codes into exceptions at the detecting operation.
    static void check(hipError_t status)
    {
        if (status != success)
            throw std::runtime_error(std::string("HIP: ") + hipGetErrorString(status));
    }

    /// @brief Reject pageable spans rather than silently losing asynchronous transfer semantics.
    static void require_pinned(const void* pointer)
    {
        hipPointerAttribute_t attributes{};
        const auto            status = hipPointerGetAttributes(&attributes, pointer);
        if (status == hipErrorInvalidValue)
            (void)last_error();
        else
            check(status);
        if (status == hipErrorInvalidValue || attributes.type != hipMemoryTypeHost)
            throw std::invalid_argument("Asynchronous HIP transfers require pinned host memory");
    }

    /// @brief Native warp/wave width, used to specialize reductions without device-side division.
    static unsigned warp_width(int device)
    {
        int width = 0;
        check(get_attribute(&width, hipDeviceAttributeWarpSize, device));
        return static_cast<unsigned>(width);
    }
    // Leave room for scalar launch arguments. HIP/AMD uses the conservative
    // 4 KiB argument budget; larger captures use stream-ordered device storage.
    static constexpr std::size_t inline_callback_limit =
#if defined(__HIP_PLATFORM_NVIDIA__)
        32704;
#else
        4032;
#endif
};
}  // namespace libewald::execution
