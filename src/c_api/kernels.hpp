#pragma once
#include <libewald/c_api/export.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <libewald/kernels/yukawa.hpp>
#include <libewald/strain.hpp>
namespace libewald::detail::c_api
{
/** @brief Internal ids shared by the C API dispatch implementations. */
inline constexpr unsigned cartesian_multipole_kind = 0;
inline constexpr unsigned coulomb_kind             = 1;
inline constexpr unsigned yukawa_kind              = 2;
inline constexpr unsigned symmetric_multipole_kind = 3;
inline constexpr unsigned tesseral_multipole_kind  = 4;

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
          std::size_t MaximumOrder>
ew_status multipole_builtin(
    double alpha, unsigned order, unsigned derivative, unsigned flags, ew_kernel** out)
{
    const auto make = [&]<std::size_t M, std::size_t D, MultipoleKernelConvention C>()
    {
        return export_builtin<E>(out,
                                 multipole_schema<R>(),
                                 flags,
                                 [&] { return Kernel<M, D, C, R>(static_cast<R>(alpha)); });
    };
    const auto select = [&]<MultipoleKernelConvention C>() -> ew_status
    {
        switch (2 * order + derivative)
        {
            case 0:
                return make.template operator()<0, 0, C>();
            case 1:
                return make.template operator()<0, 1, C>();
            case 2:
                return make.template operator()<1, 0, C>();
            case 3:
                return make.template operator()<1, 1, C>();
            case 4:
                return make.template operator()<2, 0, C>();
            case 5:
                return make.template operator()<2, 1, C>();
            case 6:
                if constexpr (MaximumOrder >= 3)
                    return make.template operator()<3, 0, C>();
                else
                    return ew_report_error(EW_INVALID_ARGUMENT, "Unsupported multipole order");
            case 7:
                if constexpr (MaximumOrder >= 3)
                    return make.template operator()<3, 1, C>();
                else
                    return ew_report_error(EW_INVALID_ARGUMENT, "Unsupported multipole order");
            case 8:
                if constexpr (MaximumOrder >= 4)
                    return make.template operator()<4, 0, C>();
                else
                    return ew_report_error(EW_INVALID_ARGUMENT, "Unsupported multipole order");
            case 9:
                if constexpr (MaximumOrder >= 4)
                    return make.template operator()<4, 1, C>();
                else
                    return ew_report_error(EW_INVALID_ARGUMENT, "Unsupported multipole order");
            default:
                return ew_report_error(EW_INVALID_ARGUMENT, "Unsupported multipole order");
        }
    };
    if (flags & EW_KERNEL_RAW_DERIVATIVE)
        return select.template operator()<MultipoleKernelConvention::raw_derivative>();
    return select.template operator()<MultipoleKernelConvention::physical_field>();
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
        return multipole_builtin<CartesianMultipoleKernel, R, E, 2>(
            alpha, order, derivative, flags, out);
    if (kind == symmetric_multipole_kind)
        return multipole_builtin<SymmetricMultipoleKernel, R, E, 4>(
            alpha, order, derivative, flags, out);
    if (kind == tesseral_multipole_kind)
        return multipole_builtin<TesseralMultipoleKernel, R, E, 4>(
            alpha, order, derivative, flags, out);
    return ew_report_error(EW_INVALID_ARGUMENT, "Unknown built-in kernel kind");
}
}  // namespace libewald::detail::c_api
