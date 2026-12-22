#include <libewald/kernels/cartesian_multipole.hpp>

#include "handles.hpp"
#include "multipole_dispatch.hpp"

namespace bridge = libewald::c_api::bridge;

ew_status cuda_cartesian_kernel(double         alpha,
                                unsigned       order,
                                unsigned       derivative,
                                ew_scalar_type precision,
                                unsigned       flags,
                                ew_kernel**    out)
{
    if (precision == EW_FLOAT32)
    {
#if LIBEWALD_C_API_CUDA_FLOAT32
        return bridge::multipole_builtin<libewald::CartesianMultipoleKernel,
                                         float,
                                         libewald::CudaExecutor,
                                         bridge::maximum_builtin_multipole_order,
                                         bridge::maximum_builtin_derivative_order>(
            alpha, order, derivative, flags, out);
#else
        return ew_report_error(EW_UNSUPPORTED, "CUDA float32 built-in kernels are disabled");
#endif
    }
    if (precision == EW_FLOAT64)
    {
#if LIBEWALD_C_API_CUDA_FLOAT64
        return bridge::multipole_builtin<libewald::CartesianMultipoleKernel,
                                         double,
                                         libewald::CudaExecutor,
                                         bridge::maximum_builtin_multipole_order,
                                         bridge::maximum_builtin_derivative_order>(
            alpha, order, derivative, flags, out);
#else
        return ew_report_error(EW_UNSUPPORTED, "CUDA float64 built-in kernels are disabled");
#endif
    }
    return ew_report_error(EW_INVALID_ARGUMENT, "Invalid scalar type");
}
