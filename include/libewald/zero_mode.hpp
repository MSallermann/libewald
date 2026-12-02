#pragma once

/**
 * @file zero_mode.hpp
 * @brief Evaluation of the spatially uniform reciprocal zero mode.
 */

#include <concepts>
#include <cstddef>
#include <libewald/kernel.hpp>
#include <libewald/tensor_contraction.hpp>
#include <libewald/tensor_field.hpp>

namespace libewald
{

namespace detail
{
/// @brief Kernel whose zero mode is represented by a tensor result.
template <class Kernel>
concept ZeroModeKernel = EwaldKernel<Kernel> && TensorArgument<typename Kernel::result_type>;
}  // namespace detail

/**
 * @brief Evaluate and broadcast a kernel's reciprocal zero-mode contribution.
 * @tparam Kernel Analytical Ewald kernel with a tensor-valued result.
 * @param kernel Analytical kernel containing the zero-mode convention.
 * @param context Kernel-specific global information required by the zero mode.
 * @param particle_count Number of result tensors to produce.
 * @return Owning tensor field containing the same zero-mode result for every particle.
 *
 * The reciprocal zero mode has no spatial phase and is therefore uniform. The
 * function evaluates ``kernel.zero_mode(context)`` once and copies that value
 * to every particle. For an integrable long-range kernel, this may be the
 * ordinary finite contribution
 *
 * @f[
 *   \frac{1}{V}\widetilde T_\mathrm{lr}(0) : \sum_j s_j.
 * @f]
 *
 * Singular or conditionally convergent kernels may instead use the context to
 * apply a regularization or boundary convention. A vanishing Fourier transform
 * at the origin gives a zero contribution.
 *
 * This contribution is separate from ``reciprocal_space_sum``, which includes
 * only nonzero reciprocal lattice vectors. This mechanical separation does not
 * imply that the zero mode is omitted from the complete Ewald sum.
 */
template <detail::ZeroModeKernel Kernel>
[[nodiscard]] auto zero_mode(const Kernel&                                  kernel,
                             const typename Kernel::zero_mode_context_type& context,
                             std::size_t                                    particle_count)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
{
    using result_type = typename Kernel::result_type;
    detail::field_for_tensor_t<result_type> results(particle_count);
    const auto                              value = kernel.zero_mode(context);
    const auto value_offsets = detail::logical_offsets<0, result_type::rank>(value);

    for (std::size_t particle = 0; particle < particle_count; ++particle)
    {
        auto result = results[particle];
        for (std::size_t component = 0; component < result_type::size; ++component)
        {
            result.data()[component] = value.data()[value_offsets[component]];
        }
    }
    return results;
}

}  // namespace libewald
