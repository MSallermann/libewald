#pragma once

/** @file backends/hipfft.hpp
 * @brief hipFFT adapter; FFT layout and lifetime management are shared.
 */
#include <hipfft/hipfft.h>

#include <libewald/execution/hip.hpp>

// Load the vendor runtime before parsing shared device kernels.
#include <libewald/backends/gpu_fft.hpp>

namespace libewald::backends
{
/// @brief Statically bound FFT entry points; execution introduces no allocations.
struct HipfftApi
{
    using runtime_type                        = libewald::execution::HipRuntime;
    using handle_type                         = hipfftHandle;
    using complex_type                        = hipfftComplex;
    using double_complex_type                 = hipfftDoubleComplex;
    static constexpr auto create              = hipfftCreate;
    static constexpr auto destroy             = hipfftDestroy;
    static constexpr auto set_auto_allocation = hipfftSetAutoAllocation;
    static constexpr auto make_plan_many      = hipfftMakePlanMany;
    static constexpr auto set_stream          = hipfftSetStream;
    static constexpr auto set_work_area       = hipfftSetWorkArea;
    static constexpr auto exec_r2c            = hipfftExecR2C;
    static constexpr auto exec_d2z            = hipfftExecD2Z;
    static constexpr auto exec_c2r            = hipfftExecC2R;
    static constexpr auto exec_z2d            = hipfftExecZ2D;
    static constexpr auto exec_c2c            = hipfftExecC2C;
    static constexpr auto exec_z2z            = hipfftExecZ2Z;
    static constexpr auto c2c                 = HIPFFT_C2C;
    static constexpr auto z2z                 = HIPFFT_Z2Z;
    static constexpr auto r2c                 = HIPFFT_R2C;
    static constexpr auto d2z                 = HIPFFT_D2Z;
    static constexpr auto c2r                 = HIPFFT_C2R;
    static constexpr auto z2d                 = HIPFFT_Z2D;
    static constexpr auto forward             = HIPFFT_FORWARD;
    static constexpr auto inverse             = HIPFFT_BACKWARD;

    /// @brief Report planning/submission errors without hiding the vendor status.
    static void check(hipfftResult result)
    {
        if (result != HIPFFT_SUCCESS)
            throw std::runtime_error("hipFFT failed with status " +
                                     std::to_string(static_cast<int>(result)));
    }
};
}  // namespace libewald::backends

namespace libewald::backends
{
/** @brief Batched complex and native in-place real FFTs on HipExecutor.
 * Plans reuse caller-owned scratch and bind the supplied stream at submission.
 * Both precisions, odd/even grids, and derivative batches use the same layouts
 * as the other GPU backend. Finish queued work before releasing buffers/plans.
 */
template <std::floating_point Real = double>
using HipfftBackend = libewald::backends::GpuFftBackend<Real, libewald::backends::HipfftApi>;
#if defined(__CUDACC__) || defined(__HIPCC__)
static_assert(FftBackendFor<HipfftBackend<>, HipExecutor>);
static_assert(FftBackendFor<HipfftBackend<float>, HipExecutor>);
#endif
}  // namespace libewald::backends
// Preserve the established application-facing names.
namespace libewald
{
using backends::HipfftBackend;
}  // namespace libewald
