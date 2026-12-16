#pragma once

/** @file ewald/summation/concepts.hpp
 * @brief Concepts shared by the prepared Ewald contribution stages.
 */

#include <libewald/core/boundary.hpp>
#include <libewald/ewald/summation/real_space.hpp>
#include <libewald/ewald/summation/reciprocal_space.hpp>
#include <libewald/ewald/summation/self_correction.hpp>
#include <libewald/ewald/summation/zero_mode.hpp>

namespace libewald::detail
{
/** @brief Kernel accepted by every contribution of a complete Ewald evaluation. */
template <class Kernel>
concept EwaldSummationKernel =
    RealSpaceSummationKernel<Kernel> && ReciprocalSpaceSummationKernel<Kernel> &&
    SelfCorrectionKernel<Kernel> && ZeroModeKernel<Kernel>;

/**
 * @brief Kernel supplying an optional prepared-plan boundary contribution.
 *
 * The hook is deliberately separate from ``zero_mode``: a slab correction is
 * a change of the 3D periodic boundary convention, not necessarily the
 * reciprocal k=0 term itself.
 */
template <class Kernel>
concept BoundarySummationKernel =
    EwaldSummationKernel<Kernel> &&
    requires(const Kernel&                                            kernel,
             const BoundaryGeometry<detail::kernel_scalar_t<Kernel>>& geometry,
             const typename Kernel::zero_mode_context_type&           context,
             const typename Kernel::coordinate_type&                  position,
             detail::kernel_output_t<typename Kernel::result_type>    output) {
        { kernel.boundary_term_is_uniform() } noexcept -> std::same_as<bool>;
        {
            kernel.boundary_term(context, geometry, position, output)
        } noexcept -> std::same_as<void>;
    };
}  // namespace libewald::detail
