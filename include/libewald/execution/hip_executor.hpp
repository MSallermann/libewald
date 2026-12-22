#pragma once

/** @file execution/hip_executor.hpp
 * @brief Hip execution policy using the shared, statically bound GPU implementation.
 */
#include <libewald/execution/gpu/hip_runtime.hpp>

// Device intrinsics must be declared before parsing the shared kernel bodies.
#include <libewald/execution/gpu/executor.hpp>

namespace libewald::execution
{
/// @brief Indexed execution and native-width reductions on a borrowed Hip stream.
/// Selects/restores its device; queued work and the stream must outlive submission.
using HipExecutor = libewald::execution::GpuExecutor<libewald::execution::HipRuntime>;

#if defined(__CUDACC__) || defined(__HIPCC__)
static_assert(ExecutionPolicy<HipExecutor>);
static_assert(SumExecutionPolicy<HipExecutor>);
static_assert(!HostExecutionPolicy<HipExecutor>);
#endif
}  // namespace libewald::execution
// Preserve the established application-facing names.
namespace libewald
{
using execution::HipExecutor;
}  // namespace libewald
