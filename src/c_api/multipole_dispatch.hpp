#pragma once

#include <libewald/kernels/cartesian_multipole.hpp>

#include "kernel_dispatch.hpp"

namespace libewald::detail::c_api
{
template <template <std::size_t, std::size_t, MultipoleKernelConvention, class> class Kernel,
          class R,
          class E,
          std::size_t               MaximumDerivativeOrder,
          MultipoleKernelConvention Convention,
          std::size_t               Order,
          std::size_t               DerivativeOrder = 0>
ew_status dispatch_multipole_derivative(double      alpha,
                                        unsigned    derivative,
                                        unsigned    flags,
                                        ew_kernel** out)
{
    if constexpr (DerivativeOrder <= MaximumDerivativeOrder)
    {
        if (derivative == DerivativeOrder)
            return export_builtin<E>(
                out,
                multipole_schema<R>(),
                flags,
                [&]
                { return Kernel<Order, DerivativeOrder, Convention, R>(static_cast<R>(alpha)); });
        return dispatch_multipole_derivative<Kernel,
                                             R,
                                             E,
                                             MaximumDerivativeOrder,
                                             Convention,
                                             Order,
                                             DerivativeOrder + 1>(alpha, derivative, flags, out);
    }
    else
        return ew_report_error(EW_INVALID_ARGUMENT, "Unsupported multipole derivative order");
}

template <template <std::size_t, std::size_t, MultipoleKernelConvention, class> class Kernel,
          class R,
          class E,
          std::size_t               MaximumOrder,
          std::size_t               MaximumDerivativeOrder,
          MultipoleKernelConvention Convention,
          std::size_t               Order = 0>
ew_status dispatch_multipole_order(
    double alpha, unsigned order, unsigned derivative, unsigned flags, ew_kernel** out)
{
    if constexpr (Order <= MaximumOrder)
    {
        if (order == Order)
            return dispatch_multipole_derivative<Kernel,
                                                 R,
                                                 E,
                                                 MaximumDerivativeOrder,
                                                 Convention,
                                                 Order>(alpha, derivative, flags, out);
        return dispatch_multipole_order<Kernel,
                                        R,
                                        E,
                                        MaximumOrder,
                                        MaximumDerivativeOrder,
                                        Convention,
                                        Order + 1>(alpha, order, derivative, flags, out);
    }
    else
        return ew_report_error(EW_INVALID_ARGUMENT, "Unsupported multipole order");
}

template <template <std::size_t, std::size_t, MultipoleKernelConvention, class> class Kernel,
          class R,
          class E,
          std::size_t MaximumOrder,
          std::size_t MaximumDerivativeOrder>
ew_status multipole_builtin(
    double alpha, unsigned order, unsigned derivative, unsigned flags, ew_kernel** out)
{
    if (flags & EW_KERNEL_RAW_DERIVATIVE)
        return dispatch_multipole_order<Kernel,
                                        R,
                                        E,
                                        MaximumOrder,
                                        MaximumDerivativeOrder,
                                        MultipoleKernelConvention::raw_derivative>(
            alpha, order, derivative, flags, out);
    return dispatch_multipole_order<Kernel,
                                    R,
                                    E,
                                    MaximumOrder,
                                    MaximumDerivativeOrder,
                                    MultipoleKernelConvention::physical_potential>(
        alpha, order, derivative, flags, out);
}

}  // namespace libewald::detail::c_api
