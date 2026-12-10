#include <libewald/kernels/cartesian_multipole.hpp>

#include "handles.hpp"
#include "multipole_dispatch.hpp"

namespace bridge = libewald::detail::c_api;

ew_status cuda_cartesian_kernel(double         alpha,
                                unsigned       order,
                                unsigned       derivative,
                                ew_scalar_type precision,
                                unsigned       flags,
                                ew_kernel**    out)
{
    return precision == EW_FLOAT32
               ? bridge::multipole_builtin<libewald::CartesianMultipoleKernel,
                                           float,
                                           libewald::CudaExecutor,
                                           bridge::maximum_builtin_multipole_order,
                                           bridge::maximum_builtin_derivative_order>(
                     alpha, order, derivative, flags, out)
               : bridge::multipole_builtin<libewald::CartesianMultipoleKernel,
                                           double,
                                           libewald::CudaExecutor,
                                           bridge::maximum_builtin_multipole_order,
                                           bridge::maximum_builtin_derivative_order>(
                     alpha, order, derivative, flags, out);
}
