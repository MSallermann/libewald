#pragma once

/**
 * @file ewald/summation/zero_mode.hpp
 * @brief Evaluation of the spatially uniform reciprocal zero mode.
 */

#include <concepts>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/execution/memory.hpp>

namespace libewald
{

namespace detail
{
/// @brief Kernel whose zero mode is represented by a tensor result.
template <class Kernel>
concept ZeroModeKernel = EwaldKernel<Kernel> && TensorArgument<typename Kernel::result_type>;

template <class Result, class Results, class Executor, bool Add = false>
struct ZeroModeBroadcast
{
    typename ExecutionMemory<Executor>::template Capture<Result> value;
    Results                                                      results;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t particle) const
    {
        auto       result        = results[particle];
        const auto offsets       = logical_offsets<0, Result::rank>(result);
        const auto value_offsets = logical_offsets<0, Result::rank>(value);
        for (std::size_t c = 0; c < Result::size; ++c)
        {
            if constexpr (Add)
                result.data()[offsets[c]] += value.data()[value_offsets[c]];
            else
                result.data()[offsets[c]] = value.data()[value_offsets[c]];
        }
    }
};
/** @brief Evaluate a position-dependent boundary term for each target.
 * Used when a kernel supplies zero_mode(context, position), for example the
 * linear potential whose gradient is a uniform spherical-boundary field.
 */
template <class Kernel, class Positions, class Results, class Executor, bool Add = false>
struct ZeroModeAtPositions
{
    typename ExecutionMemory<Executor>::template Capture<Kernel> kernel;
    typename ExecutionMemory<Executor>::template Capture<typename Kernel::zero_mode_context_type>
                              context;
    Positions                 positions;
    Results                   results;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t particle) const
    {
        typename Kernel::coordinate_type position;
        for (std::size_t a = 0; a < 3; ++a) position(a) = positions[particle](a);
        const auto value   = kernel.zero_mode(context, position);
        auto       result  = results[particle];
        const auto offsets = logical_offsets<0, Kernel::result_type::rank>(result);
        for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
            if constexpr (Add)
                result.data()[offsets[c]] += value.data()[c];
            else
                result.data()[offsets[c]] = value.data()[c];
    }
};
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
 * This overload broadcasts the origin value. For position-dependent boundary
 * potentials, use the overload accepting target positions instead. The
 * function evaluates ``kernel.zero_mode(context)`` once and copies that value
 * to every particle, overwriting results. The kernel and context are evaluated
 * on the host; CUDA copies the resulting uniform tensor into the queued task.
 * The context can be reused after this call; output storage must remain alive
 * until executor.synchronize(). For an integrable long-range kernel, this may be the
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
 * This contribution is separate from the nonzero reciprocal lattice vectors.
 * ``PreparedPlan::evaluate_into`` includes it when the complete stage is
 * requested; this separation does not imply that the zero mode is omitted.
 */
template <detail::ZeroModeKernel Kernel, ExecutionPolicy Executor>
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

    const auto value = kernel.zero_mode(context);
    executor.for_each(
        results.size(),
        detail::ZeroModeBroadcast<result_type, decltype(results), Executor>{value, results});
}

/** @brief Evaluate the boundary contribution at each target position.
 * @param kernel Kernel providing the boundary convention.
 * @param context Global moments, volume, and boundary parameters.
 * @param positions Target coordinates; these fix the potential's origin.
 * @param results Output tensors, one per target; existing values are overwritten.
 * @param executor Executor for independent target evaluations.
 *
 * A uniform electric boundary field corresponds to a linear potential. Use
 * this overload for potential kernels: the overload without positions returns
 * their value at the origin. Kernels with only a uniform zero_mode(context)
 * continue to use a broadcast. Input and output buffers must remain alive
 * until the executor finishes.
 */
template <detail::ZeroModeKernel Kernel, class Positions, ExecutionPolicy Executor>
void zero_mode_into(const Kernel&                                                 kernel,
                    const typename Kernel::zero_mode_context_type&                context,
                    Positions                                                     positions,
                    detail::field_view_for_tensor_t<typename Kernel::result_type> results,
                    const Executor&                                               executor)
{
    if constexpr (requires { kernel.zero_mode(context, typename Kernel::coordinate_type{}); })
        executor.for_each(
            results.size(),
            detail::ZeroModeAtPositions<Kernel, Positions, decltype(results), Executor>{
                kernel, context, positions, results});
    else
        zero_mode_into(kernel, context, results, executor);
}

}  // namespace libewald
