#pragma once

/**
 * @file ewald/summation/zero_mode.hpp
 * @brief Evaluation of uniform or position-dependent reciprocal zero modes.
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
 * Used when zero_mode_is_uniform() is false, for example for the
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
        typename Kernel::result_type value;
        kernel.zero_mode(context, position, kernel_output(value));
        auto       result  = results[particle];
        const auto offsets = logical_offsets<0, Kernel::result_type::rank>(result);
        for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
            if constexpr (Add)
                result.data()[offsets[c]] += value.data()[c];
            else
                result.data()[offsets[c]] = value.data()[c];
    }
};

template <class Kernel, class Positions, class Results, class Executor, bool Add = false>
struct BoundaryAtPositions
{
    typename ExecutionMemory<Executor>::template Capture<Kernel> kernel;
    typename ExecutionMemory<Executor>::template Capture<typename Kernel::zero_mode_context_type>
                                              context;
    BoundaryGeometry<kernel_scalar_t<Kernel>> geometry;
    Positions                                 positions;
    Results                                   results;

    LIBEWALD_HOST_DEVICE void operator()(std::size_t particle) const
    {
        typename Kernel::coordinate_type position;
        for (std::size_t a = 0; a < 3; ++a) position(a) = positions[particle](a);
        typename Kernel::result_type value;
        kernel.boundary_term(context, geometry, position, kernel_output(value));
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

/** @brief Evaluate the boundary contribution at each target position.
 * @param kernel Kernel providing the boundary convention and uniformity query.
 * @param context Global moments, volume, and boundary parameters.
 * @param positions Target coordinates; these fix a position-dependent potential's origin.
 * @param results Output tensors, one per target; existing values are overwritten.
 * @param executor Executor for independent target evaluations or broadcasting.
 *
 * If zero_mode_is_uniform() is true, evaluate once at the coordinate origin
 * on the host and broadcast the result. Otherwise evaluate at each target in
 * the executor's memory space. Uniform kernels ignore position but implement
 * the same signature. Input and output buffers must remain alive until the
 * executor finishes. This stage is separate from the nonzero reciprocal modes;
 * it includes the kernel's finite zero mode or boundary convention.
 */
template <detail::ZeroModeKernel Kernel, class Positions, ExecutionPolicy Executor>
void zero_mode_into(const Kernel&                                                 kernel,
                    const typename Kernel::zero_mode_context_type&                context,
                    Positions                                                     positions,
                    detail::field_view_for_tensor_t<typename Kernel::result_type> results,
                    const Executor&                                               executor)
{
    if (results.empty()) return;
    if (kernel.zero_mode_is_uniform())
    {
        typename Kernel::result_type value;
        kernel.zero_mode(context, typename Kernel::coordinate_type{}, detail::kernel_output(value));
        executor.for_each(
            results.size(),
            detail::ZeroModeBroadcast<typename Kernel::result_type, decltype(results), Executor>{
                value, results});
    }
    else
        executor.for_each(
            results.size(),
            detail::ZeroModeAtPositions<Kernel, Positions, decltype(results), Executor>{
                kernel, context, positions, results});
}

}  // namespace libewald
