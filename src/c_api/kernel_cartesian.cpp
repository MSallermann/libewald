#include "kernel_extension.hpp"
#include "kernel_extensions.hpp"

namespace bridge = libewald::detail::c_api;

extern "C" ew_status ew_cartesian_multipole_create(const ew_multipole_kernel_options* options,
                                                   ew_kernel**                        result)
{
    if (result) *result = nullptr;
    return bridge::protect(
        [&]
        {
            if (!options || !result) throw std::invalid_argument("Null kernel options/output");
            bridge::validate_multipole(*options);
            if (options->backend == EW_OPENMP)
                bridge::check(cpu_cartesian_kernel(options->alpha,
                                                   options->source_order,
                                                   options->derivative_order,
                                                   options->scalar_type,
                                                   options->flags,
                                                   result));
#ifdef LIBEWALD_C_API_CUDA
            else
                bridge::check(cuda_cartesian_kernel(options->alpha,
                                                    options->source_order,
                                                    options->derivative_order,
                                                    options->scalar_type,
                                                    options->flags,
                                                    result));
#else
            else
                throw bridge::StatusError(EW_UNSUPPORTED, "CUDA is unavailable in this build");
#endif
        });
}
