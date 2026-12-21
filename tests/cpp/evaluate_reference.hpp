#pragma once

// Test fixtures use the same runtime-sized prepared workflow as library users.
// Keeping this helper here avoids reintroducing a typed plan just to construct
// an independent reference evaluation.
#include <array>
#include <libewald/ewald/evaluation.hpp>
#include <type_traits>

namespace test_support
{
using namespace libewald;

template <class Field>
auto as_field_view(const Field& field)
{
    if constexpr (requires { field.view(); })
        return FieldView<const std::remove_const_t<typename Field::value_type>>(field.view());
    else
        return FieldView<const std::remove_const_t<typename Field::value_type>>(field);
}

template <detail::EwaldSummationKernel Kernel,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto direct(const PeriodicCell<>&                          cell,
                          const Kernel&                                  kernel,
                          const PositionField&                           positions,
                          const SourceField&                             sources,
                          EwaldCutoffs<>                                 cutoffs,
                          const typename Kernel::zero_mode_context_type& zero_mode_context)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
{
    using Real          = detail::kernel_scalar_t<Kernel>;
    using Executor      = OpenMPExecutor;
    using Interpolation = DynamicBSplineInterpolation<Real>;
    const Executor                                          executor;
    std::vector<FieldKernel<Real, Executor, Interpolation>> kernels{
        FieldKernel<Real, Executor, Interpolation>(kernel)};
    PreparedPlan<Real, Executor, NoFft, Interpolation> plan(cell, cutoffs, kernels, executor);
    auto                                               workspace = plan.make_workspace(executor);
    detail::field_for_tensor_t<typename Kernel::result_type> results(positions.size());
    const EvaluationNeighbors neighbors{AllPairsNeighborList(positions.size())};
    const std::array          outputs{FieldOutput<Real>{results.view(), zero_mode_context}};
    plan.evaluate_into(
        as_field_view(positions), as_field_view(sources), outputs, workspace, neighbors, executor);
    return results;
}

#ifdef LIBEWALD_HAS_FFTW
template <detail::EwaldSummationKernel Kernel,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField,
          class Backend,
          MeshInterpolation Interpolation = CubicBSplineMeshInterpolation<>>
    requires(FftBackendFor<Backend, OpenMPExecutor> &&
             detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto mesh(const PeriodicCell<>&                          cell,
                        const Kernel&                                  kernel,
                        const PositionField&                           positions,
                        const SourceField&                             sources,
                        EwaldCutoffs<>                                 cutoffs,
                        GridShape                                      grid,
                        const typename Kernel::zero_mode_context_type& zero_mode_context,
                        Backend                                        fft_backend,
                        Interpolation                                  interpolation = {})
    -> detail::field_for_tensor_t<typename Kernel::result_type>
{
    using Real     = detail::kernel_scalar_t<Kernel>;
    using Executor = OpenMPExecutor;
    const Executor executor;
    using I = std::remove_cvref_t<Interpolation>;
    std::vector<FieldKernel<Real, Executor, I>> kernels{FieldKernel<Real, Executor, I>(kernel)};
    PreparedPlan<Real, Executor, Backend, I>    plan(
        cell,
        ParticleMeshParameters<Real>{grid, {cutoffs.real_space, cutoffs.reciprocal_space}},
        kernels,
        std::move(fft_backend),
        std::move(interpolation),
        executor);
    auto workspace = plan.make_workspace(executor);
    detail::field_for_tensor_t<typename Kernel::result_type> results(positions.size());
    const EvaluationNeighbors neighbors{AllPairsNeighborList(positions.size())};
    const std::array          outputs{FieldOutput<Real>{results.view(), zero_mode_context}};
    plan.evaluate_into(
        as_field_view(positions), as_field_view(sources), outputs, workspace, neighbors, executor);
    return results;
}
#endif
}  // namespace test_support
