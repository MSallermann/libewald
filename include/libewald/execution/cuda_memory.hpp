#pragma once

/** @file execution/cuda_memory.hpp
 * @brief Device and pinned-host storage for Cuda execution.
 */
#include <libewald/execution/cuda_executor.hpp>

// Load the vendor runtime before parsing shared device kernels.
#include <libewald/execution/gpu/memory.hpp>

namespace libewald::execution
{
/// @brief Move-only, value-initialized storage bound to a Cuda device.
/// Transfers require pinned host spans and remain asynchronous until synchronization.
template <class T>
using CudaBuffer = libewald::execution::GpuBuffer<T, libewald::execution::CudaRuntime>;

/// @brief Move-only pinned host storage; keep it alive until transfers complete.
template <class T>
using CudaHostBuffer = libewald::execution::GpuHostBuffer<T, libewald::execution::CudaRuntime>;
}  // namespace libewald::execution
// Preserve the established application-facing names.
namespace libewald
{
using execution::CudaBuffer;
using execution::CudaHostBuffer;
}  // namespace libewald
