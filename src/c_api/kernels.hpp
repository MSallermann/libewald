#pragma once
#include <libewald/c_api/export.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/multipole.hpp>
#include <libewald/kernels/yukawa.hpp>
#include <libewald/strain.hpp>
namespace libewald::detail::c_api
{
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
template <class R, class E>
ew_status builtin(unsigned    kind,
                  double      alpha,
                  double      kappa,
                  unsigned    order,
                  unsigned    derivative,
                  unsigned    flags,
                  ew_kernel** out)
{
    if (kind == 1)
        return export_builtin<E>(out,
                                 "libewald.empty.v1",
                                 flags,
                                 [&] { return CoulombPotentialKernel<R>(static_cast<R>(alpha)); });
    if (kind == 2)
        return export_builtin<E>(
            out,
            yukawa_schema<R>(),
            flags,
            [&] { return YukawaChargeKernel<R>(static_cast<R>(alpha), static_cast<R>(kappa)); });
    const auto make = [&]<std::size_t M, std::size_t D, MultipoleKernelConvention C>()
    {
        return export_builtin<E>(out,
                                 multipole_schema<R>(),
                                 flags,
                                 [&]
                                 { return MultipoleKernel<M, D, C, R>(static_cast<R>(alpha)); });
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
            default:
                return ew_report_error(EW_INVALID_ARGUMENT, "Unsupported multipole order");
        }
    };
    if (flags & EW_KERNEL_RAW_DERIVATIVE)
        return select.template operator()<MultipoleKernelConvention::raw_derivative>();
    return select.template operator()<MultipoleKernelConvention::physical_field>();
}
}  // namespace libewald::detail::c_api
