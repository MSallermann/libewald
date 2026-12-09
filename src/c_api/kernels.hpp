#pragma once
#include <cstddef>
#include <libewald/c_api/export.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <libewald/kernels/yukawa.hpp>
#include <libewald/strain.hpp>
namespace libewald::detail::c_api
{
#ifndef LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER
// Keep direct compilation of this internal header useful outside CMake builds.
#define LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER 4
#endif

/** @brief Internal ids shared by the C API dispatch implementations. */
inline constexpr unsigned    cartesian_multipole_kind        = 0;
inline constexpr unsigned    coulomb_kind                    = 1;
inline constexpr unsigned    yukawa_kind                     = 2;
inline constexpr unsigned    symmetric_multipole_kind        = 3;
inline constexpr unsigned    tesseral_multipole_kind         = 4;
inline constexpr std::size_t maximum_builtin_multipole_order = LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER;

template <class R>
const char* multipole_schema()
{
    return (std::same_as<R, float>) ? "libewald.multipole.f32.v1" : "libewald.multipole.f64.v1";
}
template <class R>
const char* yukawa_schema()
{
    return (std::same_as<R, float>) ? "libewald.yukawa.f32.v1" : "libewald.yukawa.f64.v1";
}
// Instantiate complete stages here; flags only select precompiled implementations.
template <class E, class Factory>
ew_status export_builtin(ew_kernel** out, const char* schema, unsigned flags, Factory factory)
{
    if (flags & EW_KERNEL_STRAIN)
        return libewald::c_api::export_kernel<E>(
            out, schema, [&] { return StrainDerivativeKernel{factory()}; });
    return libewald::c_api::export_kernel<E>(out, schema, factory);
}
template <template <std::size_t, std::size_t, MultipoleKernelConvention, class> class Kernel,
          class R,
          class E,
          std::size_t               MaximumOrder,
          MultipoleKernelConvention Convention,
          std::size_t               Order = 0>
ew_status dispatch_multipole_order(
    double alpha, unsigned order, unsigned derivative, unsigned flags, ew_kernel** out)
{
    if constexpr (Order <= MaximumOrder)
    {
        if (order == Order)
        {
            if (derivative == 0)
                return export_builtin<E>(
                    out,
                    multipole_schema<R>(),
                    flags,
                    [&] { return Kernel<Order, 0, Convention, R>(static_cast<R>(alpha)); });
            if (derivative == 1)
                return export_builtin<E>(
                    out,
                    multipole_schema<R>(),
                    flags,
                    [&] { return Kernel<Order, 1, Convention, R>(static_cast<R>(alpha)); });
            return ew_report_error(EW_INVALID_ARGUMENT, "Unsupported multipole derivative order");
        }
        return dispatch_multipole_order<Kernel, R, E, MaximumOrder, Convention, Order + 1>(
            alpha, order, derivative, flags, out);
    }
    else
    {
        return ew_report_error(EW_INVALID_ARGUMENT, "Unsupported multipole order");
    }
}

template <template <std::size_t, std::size_t, MultipoleKernelConvention, class> class Kernel,
          class R,
          class E,
          std::size_t MaximumOrder>
ew_status multipole_builtin(
    double alpha, unsigned order, unsigned derivative, unsigned flags, ew_kernel** out)
{
    if (flags & EW_KERNEL_RAW_DERIVATIVE)
        return dispatch_multipole_order<Kernel,
                                        R,
                                        E,
                                        MaximumOrder,
                                        MultipoleKernelConvention::raw_derivative>(
            alpha, order, derivative, flags, out);
    return dispatch_multipole_order<Kernel,
                                    R,
                                    E,
                                    MaximumOrder,
                                    MultipoleKernelConvention::physical_field>(
        alpha, order, derivative, flags, out);
}

template <class R, class E>
ew_status builtin(unsigned    kind,
                  double      alpha,
                  double      kappa,
                  unsigned    order,
                  unsigned    derivative,
                  unsigned    flags,
                  ew_kernel** out)
{
    if (kind == coulomb_kind)
        return export_builtin<E>(out,
                                 "libewald.empty.v1",
                                 flags,
                                 [&] { return CoulombPotentialKernel<R>(static_cast<R>(alpha)); });
    if (kind == yukawa_kind)
        return export_builtin<E>(
            out,
            yukawa_schema<R>(),
            flags,
            [&] { return YukawaChargeKernel<R>(static_cast<R>(alpha), static_cast<R>(kappa)); });
    if (kind == cartesian_multipole_kind)
        return multipole_builtin<CartesianMultipoleKernel, R, E, maximum_builtin_multipole_order>(
            alpha, order, derivative, flags, out);
    if (kind == symmetric_multipole_kind)
        return multipole_builtin<SymmetricMultipoleKernel, R, E, maximum_builtin_multipole_order>(
            alpha, order, derivative, flags, out);
    if (kind == tesseral_multipole_kind)
        return multipole_builtin<TesseralMultipoleKernel, R, E, maximum_builtin_multipole_order>(
            alpha, order, derivative, flags, out);
    return ew_report_error(EW_INVALID_ARGUMENT, "Unknown built-in kernel kind");
}
}  // namespace libewald::detail::c_api
