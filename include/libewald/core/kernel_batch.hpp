#pragma once

/** @file core/kernel_batch.hpp
 * @brief Optional host batching capability for real-space pair kernels.
 */
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor_field.hpp>
#include <span>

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
namespace detail
{
template <class Real>
struct DerivativeBatchOutput
{
    template <std::size_t Order>
    std::span<Real> operator()(std::size_t component) const;
};
}  // namespace detail

/** Optional joint evaluation of orders 0 through MaxOrder across particle pairs.
 * output.template operator()<Order>(component) returns a writable scalar span
 * for a component in that derivative kernel's native result layout. A nonempty
 * span has the input pair count; an empty span requests omission of a redundant
 * component. Every requested component must be overwritten. Spans obey the
 * same count, stride, non-aliasing and lifetime rules as BatchedRealSpaceKernel.
 * Any pair count, including zero and partial batches, must be supported. The callback
 * and its spans must not be retained. No SIMD type crosses this interface.
 */
template <class Kernel, std::size_t MaxOrder>
concept BatchedRealSpaceDerivativesKernel =
    EwaldKernel<Kernel> &&
    requires(const Kernel&                                                           kernel,
             detail::const_field_view_for_tensor_t<typename Kernel::coordinate_type> displacements,
             detail::const_field_view_for_tensor_t<typename Kernel::source_type>     sources,
             detail::DerivativeBatchOutput<typename Kernel::coordinate_type::value_type> output) {
        { kernel.preferred_real_space_batch_size() } noexcept -> std::same_as<std::size_t>;
        {
            kernel.template evaluate_real_space_derivatives_batch<MaxOrder>(
                displacements, sources, output)
        } -> std::same_as<void>;
    };
}  // namespace libewald
