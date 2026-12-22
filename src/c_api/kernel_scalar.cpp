#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/yukawa.hpp>

#include "handles.hpp"
#include "kernel_extension.hpp"
#include "kernel_extensions.hpp"

namespace bridge = libewald::c_api::bridge;

extern "C" ew_status ew_coulomb_create(const ew_coulomb_kernel_options* options, ew_kernel** result)
{
    if (result) *result = nullptr;
    return bridge::protect(
        [&]
        {
            if (!options || !result) throw std::invalid_argument("Null kernel options/output");
            bridge::validate_coulomb(*options);
            if (options->backend == EW_OPENMP)
                bridge::check(cpu_scalar_kernel(bridge::coulomb_kind,
                                                options->alpha,
                                                0.0,
                                                options->scalar_type,
                                                options->flags,
                                                result));
#ifdef LIBEWALD_C_API_CUDA
            else
                bridge::check(cuda_scalar_kernel(bridge::coulomb_kind,
                                                 options->alpha,
                                                 0.0,
                                                 options->scalar_type,
                                                 options->flags,
                                                 result));
#else
            else
                throw bridge::StatusError(EW_UNSUPPORTED, "CUDA is unavailable in this build");
#endif
        });
}

extern "C" ew_status ew_yukawa_create(const ew_yukawa_kernel_options* options, ew_kernel** result)
{
    if (result) *result = nullptr;
    return bridge::protect(
        [&]
        {
            if (!options || !result) throw std::invalid_argument("Null kernel options/output");
            bridge::validate_yukawa(*options);
            if (options->backend == EW_OPENMP)
                bridge::check(cpu_scalar_kernel(bridge::yukawa_kind,
                                                options->alpha,
                                                options->kappa,
                                                options->scalar_type,
                                                options->flags,
                                                result));
#ifdef LIBEWALD_C_API_CUDA
            else
                bridge::check(cuda_scalar_kernel(bridge::yukawa_kind,
                                                 options->alpha,
                                                 options->kappa,
                                                 options->scalar_type,
                                                 options->flags,
                                                 result));
#else
            else
                throw bridge::StatusError(EW_UNSUPPORTED, "CUDA is unavailable in this build");
#endif
        });
}

namespace
{
template <class C>
C& context_object(ew_context* context)
{
    if (!context || context->size != sizeof(C) ||
        reinterpret_cast<std::uintptr_t>(context->data) % alignof(C) != 0)
        throw std::invalid_argument("Context layout mismatch");
    return *static_cast<C*>(context->data);
}
template <class R>
auto yukawa_context(double total, double volume)
{
    typename libewald::YukawaChargeKernel<R>::zero_mode_context_type context;
    context.total_charge = static_cast<R>(total);
    context.volume       = static_cast<R>(volume);
    if (!std::isfinite(context.total_charge) || !std::isfinite(context.volume) ||
        context.volume <= 0)
        throw std::invalid_argument("Invalid Yukawa context");
    return context;
}
}  // namespace

extern "C" ew_status ew_yukawa_context_create(ew_scalar_type precision,
                                              double         total,
                                              double         volume,
                                              ew_context**   result)
{
    if (result) *result = nullptr;
    return bridge::protect(
        [&]
        {
            if (!result) throw std::invalid_argument("Null context output");
            if (precision == EW_FLOAT32)
                bridge::check(libewald::c_api::export_context(
                    result,
                    bridge::yukawa_schema<float>(),
                    [&] { return yukawa_context<float>(total, volume); }));
            else if (precision == EW_FLOAT64)
                bridge::check(libewald::c_api::export_context(
                    result,
                    bridge::yukawa_schema<double>(),
                    [&] { return yukawa_context<double>(total, volume); }));
            else
                throw std::invalid_argument("Invalid scalar type");
        });
}

extern "C" ew_status ew_yukawa_context_update(ew_context* context, double total, double volume)
{
    return bridge::protect(
        [&]
        {
            if (!context) throw std::invalid_argument("Null context");
            if (context->schema == bridge::yukawa_schema<float>())
                context_object<libewald::YukawaChargeKernel<float>::zero_mode_context_type>(
                    context) = yukawa_context<float>(total, volume);
            else if (context->schema == bridge::yukawa_schema<double>())
                context_object<libewald::YukawaChargeKernel<double>::zero_mode_context_type>(
                    context) = yukawa_context<double>(total, volume);
            else
                throw std::invalid_argument("Wrong context schema");
        });
}
