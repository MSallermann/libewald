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
 * to every particle. Construction of the context is kernel-specific because a
 * zero mode may depend on global source moments, cell geometry, or boundary
 * conditions.
 *
 * This contribution is separate from ``reciprocal_space_sum``, which includes
 * only nonzero reciprocal lattice vectors.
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
