#pragma once
#include <libewald/ewald/direct.hpp>
// Test fixtures create fresh plans to check prepared evaluations against a rebuild.
namespace test_support
{
using namespace libewald;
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
    const OpenMPExecutor   executor;
    const EwaldPlan        plan(cell, kernel, cutoffs, executor);
    EwaldWorkspace<Kernel> workspace(plan.reciprocal_vectors().size(), executor);
    detail::field_for_tensor_t<typename Kernel::result_type> results(positions.size());
    const AllPairsNeighborList                               neighbors(positions.size());
    evaluate_into(plan,
                  positions,
                  sources,
                  results.view(),
                  zero_mode_context,
                  workspace,
                  neighbors,
                  executor);
    return results;
}

}  // namespace test_support

#ifdef LIBEWALD_HAS_FFTW
#include <libewald/ewald/particle_mesh.hpp>
namespace test_support
{
// clang-format off
template <detail::EwaldSummationKernel Kernel,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField,
          FftBackend                FftBackend,
          MeshInterpolation             Interpolation = CubicBSplineMeshInterpolation<>>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto mesh(
    const PeriodicCell<>&                            cell,
    const Kernel&                                  kernel,
    const PositionField&                           positions,
    const SourceField&                             sources,
    EwaldCutoffs<>                                   cutoffs,
    GridShape                                      grid,
    const typename Kernel::zero_mode_context_type& zero_mode_context,
    FftBackend                                     fft_backend,
    Interpolation                                  interpolation = {})
    -> detail::field_for_tensor_t<typename Kernel::result_type>
// clang-format on
{
    detail::validate_cutoff(cutoffs.real_space);
    const OpenMPExecutor executor;

    const ParticleMeshPlan plan(cell,
                                kernel,
                                ParticleMeshParameters<>{
                                    .grid                    = grid,
                                    .reciprocal_space_cutoff = cutoffs.reciprocal_space,
                                    .real_space_cutoff       = cutoffs.real_space,
                                },
                                std::move(fft_backend),
                                std::move(interpolation),
                                executor);

    ParticleMeshWorkspace workspace(plan, executor);

    detail::field_for_tensor_t<typename Kernel::result_type> results(positions.size());
    const AllPairsNeighborList                               neighbors(positions.size());
    evaluate_into(plan,
                  positions,
                  sources,
                  results.view(),
                  zero_mode_context,
                  workspace,
                  neighbors,
                  executor);
    return results;
}

// clang-format off
template <detail::ReciprocalSpaceSummationKernel Kernel,
          FftBackend                         FftBackend,
          MeshInterpolation                      Interpolation,
          detail::TensorFieldArgument            PositionField,
          detail::TensorFieldArgument            SourceField>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto mesh_reciprocal(
    const ParticleMeshPlan<Kernel, FftBackend, Interpolation>& plan,
    const PositionField&                                      positions,
    const SourceField&                                        sources)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
// clang-format on
{
    detail::field_for_tensor_t<typename Kernel::result_type> results(positions.size());
    ParticleMeshWorkspace workspace(plan, libewald::OpenMPExecutor{1});
    particle_mesh_reciprocal_sum_into(
        plan, positions, sources, results.view(), workspace, OpenMPExecutor{1});
    return results;
}

}  // namespace test_support
#endif
