#include "neighbors.hpp"
#include "prepared_plan.hpp"
#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
#endif
using namespace libewald;
namespace bridge = libewald::c_api::bridge;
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
            c,
            o,
            k,
            n,
            e,
            FftwBackend<R>(
                o.method == EW_PME ? o.fft_threads : 1,
                o.method == EW_PME ? bridge::transform(o.transform) : FftTransform::complex));
#else
        return std::make_unique<bridge::PreparedPlan<R, OpenMPExecutor, NoFft>>(
            c, o, k, n, e, NoFft{});
#endif
    };
    return o.scalar_type == EW_FLOAT32 ? make.template operator()<float>()
                                       : make.template operator()<double>();
}
std::unique_ptr<ew_neighbor_list> make_cpu_neighbors(ew_scalar_type scalar)
{
    if (scalar == EW_FLOAT32) return std::make_unique<bridge::Neighbors<float, OpenMPExecutor>>();
    return std::make_unique<bridge::Neighbors<double, OpenMPExecutor>>();
}
