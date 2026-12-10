#pragma once
/** @file ewald/mesh/reciprocal.hpp
 * @brief Shared CPU/CUDA reciprocal mesh pipeline.
 */
#include <libewald/ewald/mesh/tasks.hpp>

namespace libewald
{
/** @brief Overwrite one reciprocal field using prepared meshes and FFT scratch.
 * No allocation or synchronization occurs. Zero mode, self correction and real
 * space are applied by the complete evaluate_into entry point.
 */
// clang-format off
template <detail::ReciprocalSpaceSummationKernel Kernel, FftBackend Backend,
          MeshInterpolation Interpolation, ExecutionPolicy Executor,
          detail::TensorFieldArgument Positions, detail::TensorFieldArgument Sources>
    requires(detail::field_matches_tensor<Positions, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<Sources, typename Kernel::source_type>())
void particle_mesh_reciprocal_sum_into(
    const ParticleMeshPlan<Kernel, Backend, Interpolation, Executor>& plan,
    const Positions& positions, const Sources& sources,
    detail::field_view_for_tensor_t<typename Kernel::result_type> results,
    ParticleMeshWorkspace<Kernel, Backend, Interpolation, Executor>& workspace,
    const Executor& executor)
// clang-format on
{
    if (positions.size() != sources.size() || positions.size() != results.size())
        throw std::invalid_argument("Position, source, and result counts must match");
    plan.validate(executor);
    workspace.validate(plan, executor);
    detail::mesh_reciprocal(plan, positions, sources, std::tuple{results}, workspace, executor);
}
}  // namespace libewald
