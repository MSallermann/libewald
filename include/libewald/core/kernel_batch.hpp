#pragma once

/** @file core/kernel_batch.hpp
 * @brief Optional host batching capability for real-space pair kernels.
 */
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor_field.hpp>

namespace libewald
{
namespace detail
{
template <class TensorType, std::size_t... Axes>
auto const_field_view_for_tensor(std::index_sequence<Axes...>)
    -> TensorFieldView<const typename TensorType::value_type, TensorType::extents[Axes]...>;

template <class TensorType>
using const_field_view_for_tensor_t =
    decltype(const_field_view_for_tensor<TensorType>(std::make_index_sequence<TensorType::rank>{}));
}  // namespace detail

/** Optional batch evaluation, independent of SIMD width and instruction set.
 * Inputs and output have equal pair counts and unit field-axis strides. Tensor
 * components may be separated by padding. Each output is overwritten with the
 * corresponding pair field, without summing across pairs. Inputs are read-only
 * and output does not overlap them. No SIMD alignment is promised.
 *
 * The preferred batch size must be positive. Evaluation must accept any count,
 * including zero and partial batches, and must not throw for valid inputs.
 * The host evaluator selects this capability automatically when present.
 */
template <class Kernel>
concept BatchedRealSpaceKernel =
    EwaldKernel<Kernel> &&
    requires(const Kernel&                                                           kernel,
             detail::const_field_view_for_tensor_t<typename Kernel::coordinate_type> displacements,
             detail::const_field_view_for_tensor_t<typename Kernel::source_type>     sources,
             detail::field_view_for_tensor_t<typename Kernel::result_type>           results) {
        { kernel.preferred_real_space_batch_size() } noexcept -> std::same_as<std::size_t>;
        { kernel.evaluate_real_space_batch(displacements, sources, results) } -> std::same_as<void>;
    };
}  // namespace libewald
