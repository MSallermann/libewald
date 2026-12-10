#include <libewald/kernels/symmetric_multipole.hpp>

#include "handles.hpp"
#include "multipole_dispatch.hpp"

namespace bridge = libewald::detail::c_api;

ew_status cuda_symmetric_kernel(double         alpha,
                                unsigned       order,
                                unsigned       derivative,
                                ew_scalar_type precision,
                                unsigned       flags,
                                ew_kernel**    out)
{
    return precision == EW_FLOAT32
               ? bridge::multipole_builtin<libewald::SymmetricMultipoleKernel,
                                           float,
                                           libewald::CudaExecutor,
                                           bridge::maximum_builtin_multipole_order,
                                           bridge::maximum_builtin_derivative_order>(
                     alpha, order, derivative, flags, out)
               : bridge::multipole_builtin<libewald::SymmetricMultipoleKernel,
                                           double,
                                           libewald::CudaExecutor,
                                           bridge::maximum_builtin_multipole_order,
                                           bridge::maximum_builtin_derivative_order>(
                     alpha, order, derivative, flags, out);
}
