#pragma once

/** @file execution/cuda_memory.hpp
 * @brief Device and pinned-host storage for Cuda execution.
 */
#include <libewald/execution/cuda_executor.hpp>

// Load the vendor runtime before parsing shared device kernels.
#include <libewald/detail/gpu/memory.hpp>

namespace libewald
{
/// @brief Move-only, value-initialized storage bound to a Cuda device.
/// Transfers require pinned host spans and remain asynchronous until synchronization.
template <class T>
using CudaBuffer = detail::GpuBuffer<T, detail::CudaRuntime>;

/// @brief Move-only pinned host storage; keep it alive until transfers complete.
template <class T>
using CudaHostBuffer = detail::GpuHostBuffer<T, detail::CudaRuntime>;
}  // namespace libewald
