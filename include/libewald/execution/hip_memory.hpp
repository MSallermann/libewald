#pragma once

/** @file execution/hip_memory.hpp
 * @brief Device and pinned-host storage for Hip execution.
 */
#include <libewald/execution/hip_executor.hpp>

// Load the vendor runtime before parsing shared device kernels.
#include <libewald/execution/gpu/memory.hpp>

namespace libewald::execution
{
/// @brief Move-only, value-initialized storage bound to a Hip device.
/// Transfers require pinned host spans and remain asynchronous until synchronization.
template <class T>
using HipBuffer = libewald::execution::GpuBuffer<T, libewald::execution::HipRuntime>;

/// @brief Move-only pinned host storage; keep it alive until transfers complete.
template <class T>
using HipHostBuffer = libewald::execution::GpuHostBuffer<T, libewald::execution::HipRuntime>;
}  // namespace libewald::execution
// Preserve the established application-facing names.
namespace libewald
{
using execution::HipBuffer;
using execution::HipHostBuffer;
}  // namespace libewald
