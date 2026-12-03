#pragma once

/**
 * @file particle_mesh_ewald_sum.hpp
 * @brief Complete Ewald summation with an FFT particle-mesh reciprocal stage.
 */

#include <libewald/ewald_plan.hpp>
#include <libewald/ewald_sum.hpp>
#include <libewald/execution.hpp>
#include <libewald/mesh_interpolation.hpp>
#include <libewald/particle_mesh_sum.hpp>
#include <libewald/tensor_field.hpp>
#include <stdexcept>
#include <utility>

namespace libewald
{
/**
 * @brief Evaluate a complete particle-mesh Ewald sum into existing storage.
 * @tparam Kernel Analytical kernel accepted by every Ewald contribution.
 * @tparam FftBackend Transform backend used by the reciprocal-space plan.
 * @tparam Interpolation Particle assignment and interpolation policy.
 * @tparam PositionField Owning field or field view of Cartesian positions.
 * @tparam SourceField Owning field or field view of tensor sources.
 * @tparam Executor Serial or parallel callback executor for non-mesh stages.
 * @param plan Prepared particle-mesh reciprocal plan.
 * @param real_space_cutoff Positive finite real-space truncation radius.
 * @param real_space_translations Candidate periodic translations for the real-space cutoff.
 * @param positions Cartesian particle positions.
 * @param sources Tensor sources carried by the particles.
 * @param results Output field overwritten with the complete result.
 * @param zero_mode_context Kernel-specific global information for the zero mode.
 * @param workspace Caller-owned FFT mesh storage compatible with ``plan``.
 * @param neighbors Duplicate-free candidate source indices for each target.
 * @param executor Loop executor used by the real-space, self, and zero stages.
 * @throws std::invalid_argument If the cutoff, fields, or workspace are invalid.
 *
 * The function evaluates
 *
 * @f[
 * y = y_\mathrm{real} + y_\mathrm{mesh} - y_\mathrm{self} + y_0.
 * @f]
 *
 * The reciprocal mesh evaluation overwrites ``results`` first. The real-space,
 * self, and zero-mode terms are then accumulated into it. The FFT workspace
 * is not resized during the call. The supplied real-space translations are
 * reused for all particle pairs, so callers can cache them across evaluations.
 */
// clang-format currently produces an unreadable constrained function signature.
// clang-format off
template <detail::EwaldSummationKernel Kernel,
          HostFftBackend                FftBackend,
          MeshInterpolation             Interpolation,
          detail::TensorFieldArgument   PositionField,
          detail::TensorFieldArgument   SourceField,
          RealSpaceNeighborList         NeighborList,
          ExecutionPolicy               Executor>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
void particle_mesh_ewald_sum_into_with_translations(
    const ParticleMeshPlan<Kernel, FftBackend, Interpolation>&                    plan,
    double                                                                        real_space_cutoff,
    const std::vector<PeriodicCell::vector_type>&                                 real_space_translations,
    const PositionField&                                                         positions,
    const SourceField&                                                           sources,
    detail::field_view_for_tensor_t<typename Kernel::result_type>                results,
    const typename Kernel::zero_mode_context_type&                               zero_mode_context,
    ParticleMeshWorkspace<Kernel, FftBackend, Interpolation>&                    workspace,
    const NeighborList&                                                           neighbors,
    const Executor&                                                              executor)
// clang-format on
{
    detail::validate_cutoff(real_space_cutoff);
    detail::validate_ewald_fields<Kernel>(positions, sources, results);
    if (neighbors.particle_count() != positions.size())
    {
        throw std::invalid_argument("Neighbor-list and field particle counts must match");
    }
    if (!workspace.supports(plan, executor.concurrency()))
    {
        throw std::invalid_argument("Particle-mesh workspace does not match the plan");
    }

    particle_mesh_reciprocal_sum_into(plan, positions, sources, results, workspace, executor);
    detail::accumulate_real_space(plan.cell(),
                                  plan.kernel(),
                                  real_space_cutoff,
                                  real_space_translations,
                                  positions,
                                  sources,
                                  neighbors,
                                  results,
                                  executor);
    detail::accumulate_self_and_zero(plan.kernel(), sources, results, zero_mode_context, executor);
}

/**
 * @brief Evaluate a complete particle-mesh Ewald sum into existing storage.
 *
 * This overload prepares the real-space translation candidates for the call.
 * Repeated callers that already cache those translations should use
 * ``particle_mesh_ewald_sum_into_with_translations`` instead.
 */
// clang-format currently produces an unreadable constrained function signature.
// clang-format off
template <detail::EwaldSummationKernel Kernel,
          HostFftBackend                FftBackend,
          MeshInterpolation             Interpolation,
          detail::TensorFieldArgument   PositionField,
          detail::TensorFieldArgument   SourceField,
          RealSpaceNeighborList         NeighborList,
          ExecutionPolicy               Executor>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
void particle_mesh_ewald_sum_into(
    const ParticleMeshPlan<Kernel, FftBackend, Interpolation>&                    plan,
    double                                                                        real_space_cutoff,
    const PositionField&                                                         positions,
    const SourceField&                                                           sources,
    detail::field_view_for_tensor_t<typename Kernel::result_type>                results,
    const typename Kernel::zero_mode_context_type&                               zero_mode_context,
    ParticleMeshWorkspace<Kernel, FftBackend, Interpolation>&                    workspace,
    const NeighborList&                                                           neighbors,
    const Executor&                                                              executor)
// clang-format on
{
    const auto real_space_translations =
        real_space_lattice_translations(plan.cell(), real_space_cutoff);
    particle_mesh_ewald_sum_into_with_translations(plan,
                                                   real_space_cutoff,
                                                   real_space_translations,
                                                   positions,
                                                   sources,
                                                   results,
                                                   zero_mode_context,
                                                   workspace,
                                                   neighbors,
                                                   executor);
}

/**
 * @brief Evaluate a complete particle-mesh Ewald sum using an allocating API.
 * @tparam Interpolation Particle interpolation policy; cubic B-splines by default.
 * @param cell Periodic simulation cell.
 * @param kernel Analytical Ewald kernel.
 * @param positions Cartesian particle positions.
 * @param sources Tensor sources carried by the particles.
 * @param cutoffs Real- and reciprocal-space spherical cutoffs.
 * @param grid Number of mesh points along the fractional cell axes.
 * @param zero_mode_context Kernel-specific global information for the zero mode.
 * @param fft_backend Transform backend adapter.
 * @param interpolation Particle assignment and interpolation policy.
 * @return Owning tensor field containing the complete result.
 *
 * This convenience function constructs FFT plans and mesh storage on every
 * call. Repeated evaluations should prepare ``ParticleMeshPlan`` and
 * ``ParticleMeshWorkspace`` once and use ``particle_mesh_ewald_sum_into``.
 */
// clang-format currently produces an unreadable constrained function signature.
// clang-format off
template <detail::EwaldSummationKernel Kernel,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField,
          HostFftBackend                FftBackend,
          MeshInterpolation             Interpolation = CubicBSplineMeshInterpolation>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto particle_mesh_ewald_sum(
    const PeriodicCell&                            cell,
    const Kernel&                                  kernel,
    const PositionField&                           positions,
    const SourceField&                             sources,
    EwaldCutoffs                                   cutoffs,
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
                                ParticleMeshParameters{
                                    .grid                    = grid,
                                    .reciprocal_space_cutoff = cutoffs.reciprocal_space,
                                },
                                std::move(fft_backend),
                                std::move(interpolation));

    ParticleMeshWorkspace workspace(plan, executor.concurrency());

    detail::field_for_tensor_t<typename Kernel::result_type> results(positions.size());
    const AllPairsNeighborList                               neighbors(positions.size());
    particle_mesh_ewald_sum_into(plan,
                                 cutoffs.real_space,
                                 positions,
                                 sources,
                                 results.view(),
                                 zero_mode_context,
                                 workspace,
                                 neighbors,
                                 executor);
    return results;
}

}  // namespace libewald
