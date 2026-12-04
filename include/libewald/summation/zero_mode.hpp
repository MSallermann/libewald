#pragma once

/**
 * @file zero_mode.hpp
 * @brief Evaluation of the spatially uniform reciprocal zero mode.
 */

#include <concepts>
#include <cstddef>
#include <libewald/execution.hpp>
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
 * @tparam Executor Loop executor used for the broadcast.
 * @param kernel Analytical kernel containing the zero-mode convention.
 * @param context Kernel-specific global information required by the zero mode.
 * @param results Caller-owned output field, one tensor per particle.
 * @param executor Loop executor used to copy the uniform value.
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
template <detail::ZeroModeKernel Kernel, HostExecutionPolicy Executor>
void zero_mode_into(const Kernel&                                                 kernel,
                    const typename Kernel::zero_mode_context_type&                context,
                    detail::field_view_for_tensor_t<typename Kernel::result_type> results,
                    const Executor&                                               executor)
{
    using result_type = typename Kernel::result_type;
    if (results.empty())
    {
        return;
    }

    const auto value          = kernel.zero_mode(context);
    const auto result_offsets = detail::logical_offsets<0, result_type::rank>(results[0]);
    const auto value_offsets  = detail::logical_offsets<0, result_type::rank>(value);

    executor.for_each_worker(
        results.size(),
        [&](std::size_t particle, std::size_t worker)
        {
            static_cast<void>(worker);
            auto result = results[particle];
            for (std::size_t component = 0; component < result_type::size; ++component)
            {
                result.data()[result_offsets[component]] = value.data()[value_offsets[component]];
            }
        });
}

}  // namespace libewald
