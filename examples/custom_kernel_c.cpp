/** @file custom_kernel_c.cpp
 * @brief A compiled C factory for a non-multipole tensor kernel and its derivatives.
 * Link this translation unit with the application or put it in a shared library.
 * The numerical implementation remains ordinary C++ with inlined contraction.
 */
#include <libewald/c/export.hpp>
#include <libewald/ewald/strain.hpp>

#include "coupled_yukawa.hpp"

extern "C" ew_status example_yukawa_kernel(double      alpha,
                                           double      kappa,
                                           unsigned    derivative,
                                           ew_kernel** out)
{
    if (out) *out = nullptr;
    if (!(alpha > 0) || !(kappa > 0) || !std::isfinite(alpha) || !std::isfinite(kappa))
        return ew_report_error(EW_INVALID_ARGUMENT,
                               "alpha and kappa must be positive finite values");
    using libewald::OpenMPExecutor;
    using libewald::c_api::export_kernel;
    constexpr auto schema = "example.coupled-yukawa.f64.v1";
    switch (derivative)
    {
        case 0:
            return export_kernel<OpenMPExecutor>(
                out, schema, [&] { return example::CoupledYukawaKernel(alpha, kappa); });
        case 1:
            return export_kernel<OpenMPExecutor>(
                out, schema, [&] { return example::CoupledYukawaGradientKernel(alpha, kappa); });
        case 2:
            return export_kernel<OpenMPExecutor>(
                out,
                schema,
                [&]
                {
                    return libewald::StrainDerivativeKernel(
                        example::CoupledYukawaKernel(alpha, kappa));
                });
        default:
            return ew_report_error(
                EW_INVALID_ARGUMENT,
                "derivative must be 0 (field), 1 (position), or 2 (cell deformation)");
    }
}
extern "C" ew_status example_yukawa_context(const double total[2], double volume, ew_context** out)
{
    if (!total || !(volume > 0) || !std::isfinite(volume) || !std::isfinite(total[0]) ||
        !std::isfinite(total[1]))
        return ew_report_error(EW_INVALID_ARGUMENT, "Invalid context values");
    return libewald::c_api::export_context(
        out,
        "example.coupled-yukawa.f64.v1",
        [&]
        {
            example::CoupledYukawaKernel::zero_mode_context_type context;
            context.total_source(0) = total[0];
            context.total_source(1) = total[1];
            context.volume          = volume;
            return context;
        });
}
