#pragma once

/** @file execution/hip_memory.hpp
 * @brief Device and pinned-host storage for Hip execution.
 */
#include <libewald/execution/hip_executor.hpp>

// Load the vendor runtime before parsing shared device kernels.
#include <libewald/detail/gpu/memory.hpp>

namespace libewald
{
/// @brief Move-only, value-initialized storage bound to a Hip device.
/// Transfers require pinned host spans and remain asynchronous until synchronization.
template <class T>
using HipBuffer = detail::GpuBuffer<T, detail::HipRuntime>;

/// @brief Move-only pinned host storage; keep it alive until transfers complete.
template <class T>
using HipHostBuffer = detail::GpuHostBuffer<T, detail::HipRuntime>;
}  // namespace libewald
