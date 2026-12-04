#pragma once
#include <libewald/c_api/export.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/multipole.hpp>
#include <libewald/kernels/yukawa.hpp>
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
template <class R, class E>
ew_status builtin(
    unsigned kind, double alpha, double kappa, unsigned order, unsigned derivative, ew_kernel** out)
{
    if (kind == 1)
        return libewald::c_api::export_kernel<E>(
            out,
            "libewald.empty.v1",
            [&] { return CoulombPotentialKernel<R>(static_cast<R>(alpha)); });
    if (kind == 2)
        return libewald::c_api::export_kernel<E>(
            out,
            yukawa_schema<R>(),
            [&] { return YukawaChargeKernel<R>(static_cast<R>(alpha), static_cast<R>(kappa)); });
    const auto make = [&]<std::size_t M, std::size_t D>()
    {
        return libewald::c_api::export_kernel<E>(
            out,
            multipole_schema<R>(),
            [&]
            {
                return MultipoleKernel<M, D, MultipoleKernelConvention::physical_field, R>(
                    static_cast<R>(alpha));
            });
    };
    switch (2 * order + derivative)
    {
        case 0:
            return make.template operator()<0, 0>();
        case 1:
            return make.template operator()<0, 1>();
        case 2:
            return make.template operator()<1, 0>();
        case 3:
            return make.template operator()<1, 1>();
        case 4:
            return make.template operator()<2, 0>();
        case 5:
            return make.template operator()<2, 1>();
        default:
            return ew_report_error(EW_INVALID_ARGUMENT, "Unsupported multipole order");
    }
}
}  // namespace libewald::detail::c_api
