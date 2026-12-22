#pragma once

/** @file backends/cufft.hpp
 * @brief cuFFT adapter; FFT layout and lifetime management are shared.
 */
#include <cufft.h>

#include <libewald/execution/cuda.hpp>

// Load the vendor runtime before parsing shared device kernels.
#include <libewald/backends/gpu_fft.hpp>

namespace libewald::backends
{
/// @brief Statically bound FFT entry points; execution introduces no allocations.
struct CufftApi
{
    using runtime_type                        = libewald::execution::CudaRuntime;
    using handle_type                         = cufftHandle;
    using complex_type                        = cufftComplex;
    using double_complex_type                 = cufftDoubleComplex;
    static constexpr auto create              = cufftCreate;
    static constexpr auto destroy             = cufftDestroy;
    static constexpr auto set_auto_allocation = cufftSetAutoAllocation;
    static constexpr auto make_plan_many      = cufftMakePlanMany;
    static constexpr auto set_stream          = cufftSetStream;
    static constexpr auto set_work_area       = cufftSetWorkArea;
    static constexpr auto exec_r2c            = cufftExecR2C;
    static constexpr auto exec_d2z            = cufftExecD2Z;
    static constexpr auto exec_c2r            = cufftExecC2R;
    static constexpr auto exec_z2d            = cufftExecZ2D;
    static constexpr auto exec_c2c            = cufftExecC2C;
    static constexpr auto exec_z2z            = cufftExecZ2Z;
    static constexpr auto c2c                 = CUFFT_C2C;
    static constexpr auto z2z                 = CUFFT_Z2Z;
    static constexpr auto r2c                 = CUFFT_R2C;
    static constexpr auto d2z                 = CUFFT_D2Z;
    static constexpr auto c2r                 = CUFFT_C2R;
    static constexpr auto z2d                 = CUFFT_Z2D;
    static constexpr auto forward             = CUFFT_FORWARD;
    static constexpr auto inverse             = CUFFT_INVERSE;

    /// @brief Report planning/submission errors without hiding the vendor status.
    static void check(cufftResult result)
    {
        if (result != CUFFT_SUCCESS)
            throw std::runtime_error("cuFFT failed with status " +
                                     std::to_string(static_cast<int>(result)));
    }
};
inline void check_cufft(cufftResult result) { CufftApi::check(result); }
}  // namespace libewald::backends

namespace libewald::backends
{
/** @brief Batched complex and native in-place real FFTs on CudaExecutor.
 * Plans reuse caller-owned scratch and bind the supplied stream at submission.
 * Both precisions, odd/even grids, and derivative batches use the same layouts
 * as the other GPU backend. Finish queued work before releasing buffers/plans.
 */
template <std::floating_point Real = double>
using CufftBackend = libewald::backends::GpuFftBackend<Real, libewald::backends::CufftApi>;
#if defined(__CUDACC__) || defined(__HIPCC__)
static_assert(FftBackendFor<CufftBackend<>, CudaExecutor>);
static_assert(FftBackendFor<CufftBackend<float>, CudaExecutor>);
#endif
}  // namespace libewald::backends
// Preserve the established application-facing names.
namespace libewald
{
using backends::CufftBackend;
}  // namespace libewald
