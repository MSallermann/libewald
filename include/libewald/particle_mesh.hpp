#pragma once

/**
 * @file particle_mesh.hpp
 * @brief Complete Ewald summation with an FFT particle-mesh reciprocal stage.
 */

#include <libewald/direct.hpp>
#include <libewald/direct/plan.hpp>
#include <libewald/execution.hpp>
#include <libewald/mesh/fields.hpp>
#include <libewald/mesh/interpolation.hpp>
#include <libewald/mesh/reciprocal.hpp>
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
 * is not resized during the call. The real-space translations are
 * owned by the plan and reused for all particle pairs and evaluations.
 */
// clang-format currently produces an unreadable constrained function signature.
// clang-format off
template <detail::EwaldSummationKernel Kernel,
          HostFftBackend                FftBackend,
          MeshInterpolation             Interpolation,
          detail::TensorFieldArgument   PositionField,
          detail::TensorFieldArgument   SourceField,
          RealSpaceNeighborList         NeighborList,
          HostExecutionPolicy               Executor>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
void evaluate_into(
    const ParticleMeshPlan<Kernel, FftBackend, Interpolation>&                    plan,
    const PositionField&                                                         positions,
    const SourceField&                                                           sources,
    detail::field_view_for_tensor_t<typename Kernel::result_type>                results,
    const typename Kernel::zero_mode_context_type&                               zero_mode_context,
    ParticleMeshWorkspace<Kernel, FftBackend, Interpolation>&                    workspace,
    const NeighborList&                                                           neighbors,
    const Executor&                                                              executor)
// clang-format on
{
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
                                  plan.real_space_cutoff(),
                                  plan.real_space_translations(),
                                  positions,
                                  sources,
                                  neighbors,
                                  results,
                                  executor);
    detail::accumulate_self_and_zero(plan.kernel(), sources, results, zero_mode_context, executor);
}

}  // namespace libewald
