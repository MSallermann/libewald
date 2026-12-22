#pragma once

#include <libewald/c/kernels/options.h>

#include <libewald/c/export.hpp>
#include <libewald/ewald/strain.hpp>

#include "kernel_ids.hpp"

namespace libewald::c_api::bridge
{
// Instantiate complete stages here; flags only select precompiled implementations.
// Multipole order recursion is kept in multipole_dispatch.hpp so scalar kernel
// translation units do not parse or instantiate the multipole dispatch.
template <class E, class Factory>
ew_status export_builtin(ew_kernel** out, const char* schema, unsigned flags, Factory factory)
{
    if (flags & EW_KERNEL_STRAIN)
        return libewald::c_api::export_kernel<E>(
            out, schema, [&] { return StrainDerivativeKernel{factory()}; });
    return libewald::c_api::export_kernel<E>(out, schema, factory);
}

}  // namespace libewald::c_api::bridge
