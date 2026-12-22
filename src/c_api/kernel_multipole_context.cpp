#include <libewald/core/tensor_operations.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>

#include "handles.hpp"
#include "kernel_extension.hpp"

namespace bridge = libewald::c_api::bridge;

namespace
{
template <class R>
auto multipole_context(const double* dipole, double volume, double permittivity)
{
    if (!dipole || std::isnan(permittivity) || permittivity < 1)
        throw std::invalid_argument("Invalid multipole context");
    libewald::MultipoleZeroModeContext<R> context;
    context.volume                = static_cast<R>(volume);
    context.external_permittivity = static_cast<R>(permittivity);
    if (!std::isfinite(context.volume) || context.volume <= 0)
        throw std::invalid_argument("Invalid multipole volume");
    for (std::size_t axis = 0; axis < 3; ++axis)
        context.total_dipole(axis) = static_cast<R>(dipole[axis]);
    if (!libewald::tensor_all_finite(context.total_dipole))
        throw std::invalid_argument("Nonfinite total dipole");
    return context;
}
template <class C>
C& context_object(ew_context* context)
{
    if (!context || context->size != sizeof(C) ||
        reinterpret_cast<std::uintptr_t>(context->data) % alignof(C) != 0)
        throw std::invalid_argument("Context layout mismatch");
    return *static_cast<C*>(context->data);
}
}  // namespace

extern "C" ew_status ew_multipole_context_create(ew_scalar_type precision,
                                                 const double   total_dipole[3],
                                                 double         volume,
                                                 double         permittivity,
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
                    bridge::multipole_schema<float>(),
                    [&] { return multipole_context<float>(total_dipole, volume, permittivity); }));
            else if (precision == EW_FLOAT64)
                bridge::check(libewald::c_api::export_context(
                    result,
                    bridge::multipole_schema<double>(),
                    [&] { return multipole_context<double>(total_dipole, volume, permittivity); }));
            else
                throw std::invalid_argument("Invalid scalar type");
        });
}

extern "C" ew_status ew_multipole_context_update(ew_context*  context,
                                                 const double total_dipole[3],
                                                 double       volume,
                                                 double       permittivity)
{
    return bridge::protect(
        [&]
        {
            if (!context) throw std::invalid_argument("Null context");
            if (context->schema == bridge::multipole_schema<float>())
                context_object<libewald::MultipoleZeroModeContext<float>>(context) =
                    multipole_context<float>(total_dipole, volume, permittivity);
            else if (context->schema == bridge::multipole_schema<double>())
                context_object<libewald::MultipoleZeroModeContext<double>>(context) =
                    multipole_context<double>(total_dipole, volume, permittivity);
            else
                throw std::invalid_argument("Wrong context schema");
        });
}
