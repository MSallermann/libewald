#pragma once
// Storage and one prepared evaluation; no setup or transfers occur in evaluate().
#include <array>
#include <functional>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <numeric>

#include "options.hpp"
#ifdef PME_SCALING_CUDA
#include <libewald/backends/cufft.hpp>
#include <libewald/execution/cuda.hpp>
#endif
namespace pme_scaling
{
// Storage transfers and descriptor construction always precede timing.
template <class Real, class Executor>
struct Storage
{
    std::vector<Real> host;
    Storage(std::size_t n, const Executor&) : host(n) {}
    Real* data() { return host.data(); }
    void  upload(const Executor&) {}
    void  download(const Executor&) {}
};
#ifdef PME_SCALING_CUDA
template <class Real>
struct Storage<Real, libewald::CudaExecutor>
{
    std::vector<Real>              host;
    libewald::CudaHostBuffer<Real> transfer;
    libewald::CudaBuffer<Real>     device;
    Storage(std::size_t count, const libewald::CudaExecutor& executor)
        : host(count), transfer(count), device(count, executor)
    {
    }
    Real* data() { return device.data(); }
    void  upload(const libewald::CudaExecutor& executor)
    {
        std::copy(host.begin(), host.end(), transfer.data());
        device.upload_async({transfer.data(), transfer.size()}, executor);
        executor.synchronize();
    }
    void download(const libewald::CudaExecutor& executor)
    {
        device.download_async({transfer.data(), transfer.size()}, executor);
        executor.synchronize();
        std::copy(transfer.data(), transfer.data() + transfer.size(), host.begin());
    }
};
#endif

template <class Real, class Shape>
libewald::FieldView<Real> view(Real* data, std::size_t count, const Shape& shape)
{
    std::vector<std::ptrdiff_t> strides(shape.size() + 1, 1);
    for (std::size_t i = shape.size(); i > 0; --i) strides[i - 1] = strides[i] * shape[i - 1];
    return {data, count, shape, strides};
}

template <class Real, class Executor, class Backend>
struct Evaluation
{
    using Interpolation = libewald::DynamicBSplineInterpolation<Real>;
    using FieldKernel   = libewald::FieldKernel<Real, Executor, Interpolation>;
    using Plan          = libewald::PreparedPlan<Real, Executor, Backend, Interpolation>;
    Storage<Real, Executor>                    result;
    libewald::MultipoleZeroModeContext<Real>   context;
    std::array<libewald::FieldOutput<Real>, 1> outputs;
    Plan                                       plan;
    typename Plan::Workspace                   workspace;

    Evaluation(const Options&                      options,
               const libewald::PeriodicCell<Real>& cell,
               const FieldKernel&                  kernel,
               const Executor&                     executor,
               Backend                             backend)
        : result(options.particles * std::accumulate(kernel.result_shape().begin(),
                                                     kernel.result_shape().end(),
                                                     std::size_t{1},
                                                     std::multiplies<>{}),
                 executor),
          outputs{libewald::FieldOutput<Real>{
              view(result.data(), options.particles, kernel.result_shape()), context}},
          plan(cell,
               libewald::ParticleMeshParameters<Real>{{options.mesh, options.mesh, options.mesh},
                                                      Real(reciprocal_cutoff),
                                                      Real(real_cutoff)},
               std::vector<FieldKernel>{kernel},
               backend,
               Interpolation{spline_order},
               executor),
          workspace(plan.make_workspace(executor))
    {
        context.volume = cell.volume();  // Conducting boundary: no dipole correction.
    }
    template <class Neighbors>
    void evaluate(const libewald::FieldView<const Real>& positions,
                  const libewald::FieldView<const Real>& sources,
                  Neighbors                              neighbors,
                  const Executor&                        executor)
    {
        plan.evaluate_into(positions, sources, outputs, workspace, neighbors, executor);
    }
};

}  // namespace pme_scaling
