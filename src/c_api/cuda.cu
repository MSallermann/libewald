#include <libewald/backends/cuda.hpp>
#include <libewald/backends/cufft.hpp>

#include "kernel_ids.hpp"
#include "neighbors.hpp"
#include "prepared_plan.hpp"
using namespace libewald;
namespace bridge = libewald::detail::c_api;
std::unique_ptr<ew_plan> make_cuda_plan(const ew_cell&         c,
                                        const ew_plan_options& o,
                                        ew_kernel* const*      k,
                                        std::size_t            n,
                                        const ew_execution&    e)
{
    if (o.scalar_type == EW_FLOAT32)
        return std::make_unique<bridge::PreparedPlan<float, CudaExecutor, CufftBackend<float>>>(
            c, o, k, n, e, CufftBackend<float>{});
    return std::make_unique<bridge::PreparedPlan<double, CudaExecutor, CufftBackend<double>>>(
        c, o, k, n, e, CufftBackend<double>{});
}
ew_status cuda_kernel(unsigned       kind,
                      double         alpha,
                      double         kappa,
                      unsigned       order,
                      unsigned       derivative,
                      ew_scalar_type precision,
                      unsigned       flags,
                      ew_kernel**    out)
{
    if (kind == bridge::cartesian_multipole_kind)
        return cuda_cartesian_kernel(alpha, order, derivative, precision, flags, out);
    if (kind == bridge::symmetric_multipole_kind)
        return cuda_symmetric_kernel(alpha, order, derivative, precision, flags, out);
    if (kind == bridge::tesseral_multipole_kind)
        return cuda_tesseral_kernel(alpha, order, derivative, precision, flags, out);
    if (kind == bridge::coulomb_kind || kind == bridge::yukawa_kind)
        return cuda_scalar_kernel(kind, alpha, kappa, precision, flags, out);
    return ew_report_error(EW_INVALID_ARGUMENT, "Unknown built-in kernel kind");
}
void validate_cuda(const ew_execution& e) { (void)bridge::executor<CudaExecutor>(e); }
void synchronize_cuda(const ew_execution& e) { bridge::executor<CudaExecutor>(e).synchronize(); }

std::unique_ptr<ew_neighbor_list> make_cuda_neighbors(ew_scalar_type scalar)
{
    if (scalar == EW_FLOAT32) return std::make_unique<bridge::Neighbors<float, CudaExecutor>>();
    return std::make_unique<bridge::Neighbors<double, CudaExecutor>>();
}
