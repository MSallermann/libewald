#pragma once

#include <libewald/c/kernels/multipole.h>
#include <libewald/c/kernels/scalar.h>

#include <cmath>
#include <libewald/c/export.hpp>

#include "kernel_ids.hpp"

namespace libewald::detail::c_api
{
inline void validate_header(std::uint32_t abi, std::size_t size, std::size_t expected)
{
    if (abi != EW_ABI_VERSION || size != expected)
        throw std::invalid_argument("Kernel options ABI mismatch");
}
inline void validate_common(ew_scalar_type scalar, ew_backend backend, unsigned flags)
{
    if (scalar != EW_FLOAT32 && scalar != EW_FLOAT64)
        throw std::invalid_argument("Invalid scalar type");
    if (backend != EW_OPENMP && backend != EW_CUDA) throw std::invalid_argument("Invalid backend");
    if (flags & ~(EW_KERNEL_STRAIN | EW_KERNEL_RAW_DERIVATIVE | EW_KERNEL_ELECTRIC_FIELD))
        throw std::invalid_argument("Unknown kernel flags");
}
inline void validate_positive(double value, ew_scalar_type scalar, const char* name)
{
    const double converted =
        scalar == EW_FLOAT32 ? static_cast<double>(static_cast<float>(value)) : value;
    if (!std::isfinite(converted) || converted <= 0.0) throw std::invalid_argument(name);
}
inline void validate_multipole(const ew_multipole_kernel_options& options)
{
    validate_header(options.abi_version, options.struct_size, sizeof(options));
    validate_common(options.scalar_type, options.backend, options.flags);
    validate_positive(options.alpha, options.scalar_type, "Alpha must be positive");
    if ((options.flags & EW_KERNEL_ELECTRIC_FIELD) && options.derivative_order == 0)
        throw std::invalid_argument("Electric-field results require derivative order >= 1");
    if (options.source_order > maximum_builtin_multipole_order)
        throw StatusError(EW_UNSUPPORTED, "Unsupported multipole order");
    if (options.derivative_order > maximum_builtin_derivative_order)
        throw StatusError(EW_UNSUPPORTED, "Unsupported multipole derivative order");
}
inline void validate_coulomb(const ew_coulomb_kernel_options& options)
{
    validate_header(options.abi_version, options.struct_size, sizeof(options));
    validate_common(options.scalar_type, options.backend, options.flags);
    if (options.flags & (EW_KERNEL_RAW_DERIVATIVE | EW_KERNEL_ELECTRIC_FIELD))
        throw std::invalid_argument("Source and result conventions apply only to multipoles");
    validate_positive(options.alpha, options.scalar_type, "Alpha must be positive");
}
inline void validate_yukawa(const ew_yukawa_kernel_options& options)
{
    validate_header(options.abi_version, options.struct_size, sizeof(options));
    validate_common(options.scalar_type, options.backend, options.flags);
    if (options.flags & (EW_KERNEL_RAW_DERIVATIVE | EW_KERNEL_ELECTRIC_FIELD))
        throw std::invalid_argument("Source and result conventions apply only to multipoles");
    validate_positive(options.alpha, options.scalar_type, "Alpha must be positive");
    validate_positive(options.kappa, options.scalar_type, "Kappa must be positive");
}
}  // namespace libewald::detail::c_api
