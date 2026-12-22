#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/yukawa.hpp>

#include "handles.hpp"
#include "kernel_dispatch.hpp"

namespace bridge = libewald::c_api::bridge;

ew_status cpu_scalar_kernel(unsigned       kind,
                            double         alpha,
                            double         kappa,
                            ew_scalar_type precision,
                            unsigned       flags,
                            ew_kernel**    out)
{
    const auto make = [&]<class Real>() -> ew_status
    {
        if (kind == bridge::coulomb_kind)
            return bridge::export_builtin<libewald::OpenMPExecutor>(
                out,
                "libewald.empty.v1",
                flags,
                [&] { return libewald::CoulombPotentialKernel<Real>(static_cast<Real>(alpha)); });
        return bridge::export_builtin<libewald::OpenMPExecutor>(
            out,
            bridge::yukawa_schema<Real>(),
            flags,
            [&]
            {
                return libewald::YukawaChargeKernel<Real>(static_cast<Real>(alpha),
                                                          static_cast<Real>(kappa));
            });
    };
    if (precision == EW_FLOAT32)
    {
#if LIBEWALD_C_API_CPU_FLOAT32
        return make.template operator()<float>();
#else
        return ew_report_error(EW_UNSUPPORTED, "CPU float32 built-in kernels are disabled");
#endif
    }
    if (precision == EW_FLOAT64)
    {
#if LIBEWALD_C_API_CPU_FLOAT64
        return make.template operator()<double>();
#else
        return ew_report_error(EW_UNSUPPORTED, "CPU float64 built-in kernels are disabled");
#endif
    }
    return ew_report_error(EW_INVALID_ARGUMENT, "Invalid scalar type");
}
