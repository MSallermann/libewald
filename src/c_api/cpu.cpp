#include "kernel_ids.hpp"
#include "neighbors.hpp"
#include "prepared_plan.hpp"
#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
#endif
using namespace libewald;
namespace bridge = libewald::detail::c_api;
std::unique_ptr<ew_plan> make_cpu_plan(const ew_cell&         c,
                                       const ew_plan_options& o,
                                       ew_kernel* const*      k,
                                       std::size_t            n,
                                       const ew_execution&    e)
{
    const auto make = [&]<class R>() -> std::unique_ptr<ew_plan>
    {
#ifdef LIBEWALD_HAS_FFTW
        return std::make_unique<bridge::PreparedPlan<R, OpenMPExecutor, FftwBackend<R>>>(
            c, o, k, n, e, FftwBackend<R>(o.method == EW_PME ? o.fft_threads : 1));
#else
        return std::make_unique<bridge::PreparedPlan<R, OpenMPExecutor, NoFft>>(
            c, o, k, n, e, NoFft{});
#endif
    };
    return o.scalar_type == EW_FLOAT32 ? make.template operator()<float>()
                                       : make.template operator()<double>();
}
ew_status cpu_kernel(unsigned       kind,
                     double         alpha,
                     double         kappa,
                     unsigned       order,
                     unsigned       derivative,
                     ew_scalar_type precision,
                     unsigned       flags,
                     ew_kernel**    out)
{
    if (kind == bridge::cartesian_multipole_kind)
        return cpu_cartesian_kernel(alpha, order, derivative, precision, flags, out);
    if (kind == bridge::symmetric_multipole_kind)
        return cpu_symmetric_kernel(alpha, order, derivative, precision, flags, out);
    if (kind == bridge::tesseral_multipole_kind)
        return cpu_tesseral_kernel(alpha, order, derivative, precision, flags, out);
    if (kind == bridge::coulomb_kind || kind == bridge::yukawa_kind)
        return cpu_scalar_kernel(kind, alpha, kappa, precision, flags, out);
    return ew_report_error(EW_INVALID_ARGUMENT, "Unknown built-in kernel kind");
}

std::unique_ptr<ew_neighbor_list> make_cpu_neighbors(ew_scalar_type scalar)
{
    if (scalar == EW_FLOAT32) return std::make_unique<bridge::Neighbors<float, OpenMPExecutor>>();
    return std::make_unique<bridge::Neighbors<double, OpenMPExecutor>>();
}
