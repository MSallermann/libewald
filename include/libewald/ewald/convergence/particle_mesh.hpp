#pragma once

/**
 * @file ewald/convergence/particle_mesh.hpp
 * @brief Empirical convergence estimates for particle-mesh Ewald fields.
 */

#include <array>
#include <libewald/ewald/convergence/field.hpp>
#include <libewald/ewald/particle_mesh.hpp>

namespace libewald
{
/**
 * @brief Complete particle-mesh parameters for one field evaluation.
 *
 * A convergence study normally changes one parameter family at a time. For
 * example, keep ``cutoffs`` and spline order fixed while increasing ``grid``
 * to measure interpolation error, or keep the grid safely oversized while
 * increasing the cutoffs to measure truncation error.
 */
template <std::floating_point Real = double>
struct ParticleMeshEwaldSettings
{
    EwaldCutoffs<Real> cutoffs;  ///< Real- and reciprocal-space cutoffs.
    GridShape          grid;     ///< FFT mesh dimensions along the cell axes.
};

/**
 * @brief Estimate the remaining field error of a particle-mesh refinement.
 *
 * The three settings are evaluated with the complete particle-mesh Ewald
 * path, including real-space, self, and zero-mode terms. The returned
 * geometric-tail estimate therefore measures the field change caused by the
 * supplied refinement sequence. It is empirical rather than a rigorous error
 * bound. The kernel may be any multipole or other analytical Ewald kernel
 * accepted by ``evaluate_into`` with a particle-mesh plan.
 *
 * @param settings Coarse, medium, and fine particle-mesh settings.
 * @param cell Periodic simulation cell.
 * @param kernel Analytical Ewald kernel.
 * @param positions Cartesian particle positions.
 * @param sources Tensor sources carried by the particles.
 * @param zero_mode_context Kernel-specific zero-mode data.
 * @param fft_backend FFT backend used to evaluate each setting.
 * @param interpolation Particle assignment/interpolation policy.
 * @param difference_norm Norm used to compare successive fields.
 */
template <detail::EwaldSummationKernel Kernel,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField,
          FftBackend                   FftBackend,
          MeshInterpolation            Interpolation =
              CubicBSplineMeshInterpolation<detail::kernel_scalar_t<Kernel>>,
          class DifferenceNorm = FieldRmsDifference>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] FieldConvergenceEstimate estimate_particle_mesh_field_convergence(
    const std::array<ParticleMeshEwaldSettings<detail::kernel_scalar_t<Kernel>>, 3>& settings,
    const PeriodicCell<detail::kernel_scalar_t<Kernel>>&                             cell,
    const Kernel&                                                                    kernel,
    const PositionField&                                                             positions,
    const SourceField&                                                               sources,
    const typename Kernel::zero_mode_context_type& zero_mode_context,
    const FftBackend&                              fft_backend,
    Interpolation                                  interpolation   = {},
    DifferenceNorm                                 difference_norm = {})
{
    const auto evaluate = [&](const auto& setting)
    {
        const OpenMPExecutor   executor;
        const ParticleMeshPlan plan(cell,
                                    kernel,
                                    ParticleMeshParameters<detail::kernel_scalar_t<Kernel>>{
                                        .grid                    = setting.grid,
                                        .reciprocal_space_cutoff = setting.cutoffs.reciprocal_space,
                                        .real_space_cutoff       = setting.cutoffs.real_space},
                                    fft_backend,
                                    interpolation,
                                    executor);
        ParticleMeshWorkspace  workspace(plan, executor);
        detail::field_for_tensor_t<typename Kernel::result_type> results(positions.size());
        evaluate_into(plan,
                      positions,
                      sources,
                      results.view(),
                      zero_mode_context,
                      workspace,
                      AllPairsNeighborList(positions.size()),
                      executor);
        return results;
    };
    return estimate_field_convergence(settings, evaluate, difference_norm);
}
}  // namespace libewald
