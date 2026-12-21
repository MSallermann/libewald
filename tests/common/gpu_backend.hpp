#pragma once

// The numerical GPU tests compile unchanged for either runtime. This adapter
// is test-only; production code uses the public executor/buffer/FFT types.
#if defined(LIBEWALD_TEST_HIP)
#include <libewald/backends/hipfft.hpp>
#else
#include <libewald/backends/cufft.hpp>
#endif

namespace test_support
{
#if defined(LIBEWALD_TEST_HIP)
using GpuExecutor = libewald::HipExecutor;
template <class T>
using GpuBuffer = libewald::HipBuffer<T>;
template <class T>
using GpuHostBuffer = libewald::HipHostBuffer<T>;
template <class T = double>
using GpuFftBackend                         = libewald::HipfftBackend<T>;
using gpuError_t                            = hipError_t;
inline constexpr auto gpuGetDeviceCount     = hipGetDeviceCount;
inline constexpr auto gpuDeviceGetAttribute = hipDeviceGetAttribute;
inline constexpr auto gpuWarpSizeAttribute  = hipDeviceAttributeWarpSize;
inline constexpr auto gpuGetErrorString     = hipGetErrorString;
inline constexpr auto gpuGetLastError       = hipGetLastError;
inline constexpr auto gpuMemcpy             = hipMemcpy;
inline constexpr auto gpuMemset             = hipMemset;
inline constexpr auto gpuFree               = hipFree;
inline constexpr auto gpuStreamCreate       = hipStreamCreate;
inline constexpr auto gpuStreamDestroy      = hipStreamDestroy;
inline constexpr auto gpuGetDevice          = hipGetDevice;
inline constexpr auto gpuSetDevice          = hipSetDevice;
using gpuStream_t                           = hipStream_t;
inline constexpr auto gpuSuccess            = hipSuccess;
inline constexpr auto gpuMemcpyDeviceToHost = hipMemcpyDeviceToHost;
inline constexpr auto gpuMemcpyHostToDevice = hipMemcpyHostToDevice;
template <class T>
auto gpuMalloc(T** p, std::size_t n)
{
    return hipMalloc(reinterpret_cast<void**>(p), n);
}
#else
using GpuExecutor = libewald::CudaExecutor;
template <class T>
using GpuBuffer = libewald::CudaBuffer<T>;
template <class T>
using GpuHostBuffer = libewald::CudaHostBuffer<T>;
template <class T = double>
using GpuFftBackend                         = libewald::CufftBackend<T>;
using gpuError_t                            = cudaError_t;
inline constexpr auto gpuGetDeviceCount     = cudaGetDeviceCount;
inline constexpr auto gpuDeviceGetAttribute = cudaDeviceGetAttribute;
inline constexpr auto gpuWarpSizeAttribute  = cudaDevAttrWarpSize;
inline constexpr auto gpuGetErrorString     = cudaGetErrorString;
inline constexpr auto gpuGetLastError       = cudaGetLastError;
inline constexpr auto gpuMemcpy             = cudaMemcpy;
inline constexpr auto gpuMemset             = cudaMemset;
inline constexpr auto gpuFree               = cudaFree;
inline constexpr auto gpuStreamCreate       = cudaStreamCreate;
inline constexpr auto gpuStreamDestroy      = cudaStreamDestroy;
inline constexpr auto gpuGetDevice          = cudaGetDevice;
inline constexpr auto gpuSetDevice          = cudaSetDevice;
using gpuStream_t                           = cudaStream_t;
inline constexpr auto gpuSuccess            = cudaSuccess;
inline constexpr auto gpuMemcpyDeviceToHost = cudaMemcpyDeviceToHost;
inline constexpr auto gpuMemcpyHostToDevice = cudaMemcpyHostToDevice;
template <class T>
auto gpuMalloc(T** p, std::size_t n)
{
    return cudaMalloc(reinterpret_cast<void**>(p), n);
}
#endif
}  // namespace test_support
