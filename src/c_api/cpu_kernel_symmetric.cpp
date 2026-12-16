#include <libewald/kernels/symmetric_multipole.hpp>

#include "handles.hpp"
#include "multipole_dispatch.hpp"

namespace bridge = libewald::detail::c_api;

ew_status cpu_symmetric_kernel(double         alpha,
                               unsigned       order,
                               unsigned       derivative,
                               ew_scalar_type precision,
                               unsigned       flags,
                               ew_kernel**    out)
{
    if (precision == EW_FLOAT32)
    {
#if LIBEWALD_C_API_CPU_FLOAT32
        return bridge::multipole_builtin<libewald::SymmetricMultipoleKernel,
                                         float,
                                         libewald::OpenMPExecutor,
                                         bridge::maximum_builtin_multipole_order,
                                         bridge::maximum_builtin_derivative_order>(
            alpha, order, derivative, flags, out);
#else
        return ew_report_error(EW_UNSUPPORTED, "CPU float32 built-in kernels are disabled");
#endif
    }
    if (precision == EW_FLOAT64)
    {
#if LIBEWALD_C_API_CPU_FLOAT64
        return bridge::multipole_builtin<libewald::SymmetricMultipoleKernel,
                                         double,
                                         libewald::OpenMPExecutor,
                                         bridge::maximum_builtin_multipole_order,
                                         bridge::maximum_builtin_derivative_order>(
            alpha, order, derivative, flags, out);
#else
        return ew_report_error(EW_UNSUPPORTED, "CPU float64 built-in kernels are disabled");
#endif
    }
    return ew_report_error(EW_INVALID_ARGUMENT, "Invalid scalar type");
}
