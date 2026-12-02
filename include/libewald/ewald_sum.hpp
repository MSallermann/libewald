#pragma once

/**
 * @file ewald_sum.hpp
 * @brief Complete direct Ewald summation from its four contributions.
 */

#include <cstddef>
#include <libewald/periodic_cell.hpp>
#include <libewald/real_space_sum.hpp>
#include <libewald/reciprocal_space_sum.hpp>
#include <libewald/self_correction.hpp>
#include <libewald/tensor_field.hpp>
#include <libewald/zero_mode.hpp>
#include <stdexcept>

namespace libewald
{

namespace detail
{
/// @brief Kernel accepted by every contribution of the complete Ewald sum.
template <class Kernel>
concept EwaldSummationKernel =
    RealSpaceSummationKernel<Kernel> && ReciprocalSpaceSummationKernel<Kernel> &&
    SelfCorrectionKernel<Kernel> && ZeroModeKernel<Kernel>;
}  // namespace detail

/**
 * @brief Evaluate the complete direct Ewald sum at every particle.
 * @tparam Kernel Analytical kernel accepted by all Ewald contributions.
 * @tparam PositionField Owning field or field view matching the kernel coordinate type.
 * @tparam SourceField Owning field or field view matching the kernel source type.
 * @param cell Periodic simulation cell.
 * @param kernel Analytical kernel containing the Ewald splitting parameters.
 * @param positions Tensor field of Cartesian particle positions.
 * @param sources Tensor field of source values carried by the particles.
 * @param real_space_cutoff Positive finite real-space cutoff.
 * @param reciprocal_space_cutoff Positive finite reciprocal-space cutoff.
 * @param zero_mode_context Kernel-specific global information for the zero mode.
 * @return Owning tensor field containing the complete result at every particle.
 * @throws std::invalid_argument If the position and source counts differ or
 * either cutoff is not positive and finite.
 * @throws std::overflow_error If a lattice-vector search bound cannot be
 * represented internally.
 *
 * The returned field is the component-wise sum
 *
 * @f[
 *   y_i = y_i^\mathrm{real} + y_i^\mathrm{reciprocal}
 *       + y_i^\mathrm{self} + y_i^\mathrm{zero}.
 * @f]
 *
 * The zero-mode context must describe the same sources and cell passed to this
 * function. Its contents are kernel-specific and cannot be validated by the
 * generic summation algorithm.
 *
 * This implementation evaluates the real-space contribution by a direct pair
 * loop and the reciprocal-space contribution by a direct structure-factor
 * loop. It does not use neighbor lists, particle meshes, or FFTs.
 */
template <detail::EwaldSummationKernel Kernel,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto ewald_sum(const PeriodicCell&                            cell,
                             const Kernel&                                  kernel,
                             const PositionField&                           positions,
                             const SourceField&                             sources,
                             double                                         real_space_cutoff,
                             double                                         reciprocal_space_cutoff,
                             const typename Kernel::zero_mode_context_type& zero_mode_context)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
{
    detail::validate_cutoff(real_space_cutoff);
    detail::validate_cutoff(reciprocal_space_cutoff);
    if (positions.size() != sources.size())
    {
        throw std::invalid_argument("Position and source counts must match");
    }

    auto       results = real_space_sum(cell, kernel, positions, sources, real_space_cutoff);
    const auto reciprocal =
        reciprocal_space_sum(cell, kernel, positions, sources, reciprocal_space_cutoff);
    const auto self = self_correction(kernel, sources);
    const auto zero = zero_mode(kernel, zero_mode_context, positions.size());

    using result_type = typename Kernel::result_type;
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        auto result = results[particle];
        for (std::size_t component = 0; component < result_type::size; ++component)
        {
            result.data()[component] += reciprocal[particle].data()[component] +
                                        self[particle].data()[component] +
                                        zero[particle].data()[component];
        }
    }
    return results;
}

}  // namespace libewald
