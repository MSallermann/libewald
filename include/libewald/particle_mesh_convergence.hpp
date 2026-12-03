#pragma once

/**
 * @file particle_mesh_convergence.hpp
 * @brief Empirical convergence estimates for particle-mesh Ewald fields.
 */

#include <array>
#include <libewald/field_convergence.hpp>
#include <libewald/particle_mesh_ewald_sum.hpp>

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
struct ParticleMeshEwaldSettings
{
    EwaldCutoffs cutoffs;  ///< Real- and reciprocal-space cutoffs.
    GridShape    grid;     ///< FFT mesh dimensions along the cell axes.
};

/**
 * @brief Estimate the remaining field error of a particle-mesh refinement.
 *
 * The three settings are evaluated with the complete particle-mesh Ewald
 * path, including real-space, self, and zero-mode terms. The returned
 * geometric-tail estimate therefore measures the field change caused by the
 * supplied refinement sequence. It is empirical rather than a rigorous error
 * bound. The kernel may be any multipole or other analytical Ewald kernel
 * accepted by ``particle_mesh_ewald_sum``.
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
          HostFftBackend               FftBackend,
          MeshInterpolation            Interpolation = CubicBSplineMeshInterpolation,
          class DifferenceNorm                       = FieldRmsDifference>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] FieldConvergenceEstimate estimate_particle_mesh_field_convergence(
    const std::array<ParticleMeshEwaldSettings, 3>& settings,
    const PeriodicCell&                             cell,
    const Kernel&                                   kernel,
    const PositionField&                            positions,
    const SourceField&                              sources,
    const typename Kernel::zero_mode_context_type&  zero_mode_context,
    const FftBackend&                               fft_backend,
    Interpolation                                   interpolation   = {},
    DifferenceNorm                                  difference_norm = {})
{
    const auto evaluate = [&](const ParticleMeshEwaldSettings& setting)
    {
        return particle_mesh_ewald_sum(cell,
                                       kernel,
                                       positions,
                                       sources,
                                       setting.cutoffs,
                                       setting.grid,
                                       zero_mode_context,
                                       fft_backend,
                                       interpolation);
    };
    return estimate_field_convergence(settings, evaluate, difference_norm);
}
}  // namespace libewald
