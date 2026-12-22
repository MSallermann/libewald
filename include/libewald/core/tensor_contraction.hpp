#pragma once

/**
 * @file core/tensor_contraction.hpp
 * @brief Contraction of tensor operators with tensor-valued sources.
 */

#include <array>
#include <cstddef>
#include <libewald/core/tensor.hpp>
#include <type_traits>
#include <utility>

namespace libewald
{

namespace detail
{
/// @brief Identify owning tensors and tensor views accepted by contraction.
template <class T>
struct IsTensorArgument : std::false_type
{
};

template <class T, std::size_t Alignment, std::size_t... Extents>
struct IsTensorArgument<AlignedTensor<T, Alignment, Extents...>> : std::true_type
{
};

template <class T, std::size_t... Extents>
struct IsTensorArgument<TensorView<T, Extents...>> : std::true_type
{
};

/// @brief Owning tensor or tensor view accepted by tensor algorithms.
template <class T>
concept TensorArgument = IsTensorArgument<std::remove_cvref_t<T>>::value;

/// @brief Check that a source shape matches an operator's trailing axes.
template <class Operator, class Source>
consteval bool contraction_extents_match()
{
    constexpr std::size_t result_rank = Operator::rank - Source::rank;
    for (std::size_t axis = 0; axis != Source::rank; ++axis)
    {
        if (Operator::extents[result_rank + axis] != Source::extents[axis])
        {
            return false;
        }
    }
    return true;
}

/// @brief Form a naturally aligned tensor from the leading operator extents.
template <class Element, class Operator, std::size_t... Axes>
auto contraction_result_type(std::index_sequence<Axes...>)
    -> Tensor<Element, Operator::extents[Axes]...>;

/// @brief Return whether a tensor uses contiguous row-major strides.
template <TensorArgument TensorType>
LIBEWALD_HOST_DEVICE bool is_contiguous(const TensorType& tensor) noexcept
{
    constexpr auto shape           = TensorType::extents;
    std::ptrdiff_t expected_stride = 1;
    for (std::size_t axis = TensorType::rank; axis > 0; --axis)
    {
        const std::size_t current_axis = axis - 1;
        if (tensor.strides()[current_axis] != expected_stride)
        {
            return false;
        }
        expected_stride *= static_cast<std::ptrdiff_t>(shape[current_axis]);
    }
    return true;
}

/// @brief Compute the component count of a consecutive group of tensor axes.
template <class TensorType, std::size_t FirstAxis, std::size_t AxisCount>
consteval std::size_t axis_product()
{
    static_assert(FirstAxis + AxisCount <= TensorType::rank);
    std::size_t result = 1;
    for (std::size_t axis = FirstAxis; axis != FirstAxis + AxisCount; ++axis)
    {
        result *= TensorType::extents[axis];
    }
    return result;
}

/**
 * @brief Compute one flattened logical component offset.
 *
 * This is the scalar counterpart of ``logical_offsets``. It avoids materializing
 * an offset table, which is useful in device code when a tensor has many logical
 * components and only a few are consumed at a time.
 */
template <std::size_t FirstAxis, std::size_t AxisCount, TensorArgument TensorType>
LIBEWALD_HOST_DEVICE constexpr std::ptrdiff_t logical_offset(const TensorType& tensor,
                                                             std::size_t linear_index) noexcept
{
    constexpr auto        shape           = TensorType::extents;
    constexpr std::size_t component_count = axis_product<TensorType, FirstAxis, AxisCount>();
    assert(linear_index < component_count);
    const auto     strides   = tensor.strides();
    std::size_t    remainder = linear_index;
    std::ptrdiff_t offset    = 0;
    for (std::size_t axis = FirstAxis + AxisCount; axis > FirstAxis; --axis)
    {
        const std::size_t current_axis = axis - 1;
        const std::size_t coordinate   = remainder % shape[current_axis];
        remainder /= shape[current_axis];
        offset += static_cast<std::ptrdiff_t>(coordinate) * strides[current_axis];
    }
    return offset;
}

/**
 * @brief Precompute storage offsets for a consecutive group of logical axes.
 *
 * The selected axes are the half-open range
 * ``[FirstAxis, FirstAxis + AxisCount)``. Their logical coordinates are
 * enumerated in row-major order, with the last selected axis varying fastest.
 * For each flattened index, the returned value is the corresponding offset
 * from ``tensor.data()`` in elements:
 *
 * ``offset = sum(coordinate[axis] * stride[axis])``.
 *
 * The extents and the size of the returned array are known at compile time,
 * while the strides are read from the tensor at runtime. Consequently, this
 * works for contiguous tensors as well as strided, transposed, and reversed
 * views. Offsets are expressed in elements rather than bytes and may be
 * negative when a view has a negative stride. If ``AxisCount`` is zero, the
 * function returns a single zero offset.
 *
 * Compute the mapping once when a tensor view is reused in a loop instead of
 * repeatedly converting flattened component indices to coordinates.
 *
 * @tparam FirstAxis First axis included in the selected range.
 * @tparam AxisCount Number of consecutive axes included in the range.
 * @tparam TensorType Tensor or tensor-view type satisfying TensorArgument.
 * @param tensor Tensor whose logical axes and storage strides are used.
 * @return An array mapping each flattened logical index to a storage offset.
 */
template <std::size_t FirstAxis, std::size_t AxisCount, TensorArgument TensorType>
LIBEWALD_HOST_DEVICE constexpr auto logical_offsets(const TensorType& tensor) noexcept
    -> std::array<std::ptrdiff_t, axis_product<TensorType, FirstAxis, AxisCount>()>
{
    constexpr std::size_t component_count = axis_product<TensorType, FirstAxis, AxisCount>();
    std::array<std::ptrdiff_t, component_count> offsets{};
    for (std::size_t linear_index = 0; linear_index < component_count; ++linear_index)
        offsets[linear_index] = logical_offset<FirstAxis, AxisCount>(tensor, linear_index);
    return offsets;
}
}  // namespace detail

/**
 * @brief Storage offsets reused by repeated tensor contractions.
 *
 * The offsets are measured in elements relative to the data pointers of the
 * operator and source objects. They describe the logical layouts, not the
 * values stored in those objects, so a layout can be reused for different
 * tensors with the same shapes and strides. Construct one with
 * ``make_contraction_layout``.
 *
 * @tparam Operator Tensor-like operator type.
 * @tparam Source Tensor-like source type.
 *
 * @warning The caller must rebuild the layout when either object's strides
 * change. The contraction overload taking a layout does not inspect or verify
 * the strides on every call.
 */
template <libewald::detail::TensorArgument Operator, libewald::detail::TensorArgument Source>
struct TensorContractionLayout
{
    using operator_type = std::remove_cvref_t<Operator>;
    using source_type   = std::remove_cvref_t<Source>;

    static_assert(operator_type::rank >= source_type::rank,
                  "The operator rank must be at least the source rank");
    static_assert(libewald::detail::contraction_extents_match<operator_type, source_type>(),
                  "The source shape must match the operator's trailing axes");

    /// Offset for every logical operator component in row-major order.
    std::array<std::ptrdiff_t, operator_type::size> operator_offsets{};
    /// Offset for every logical source component in row-major order.
    std::array<std::ptrdiff_t, source_type::size> source_offsets{};
};

/**
 * @brief Build reusable offsets for a tensor contraction.
 * @param tensor_operator Operator whose storage layout is recorded.
 * @param source Source whose storage layout is recorded.
 * @return A layout that may be reused while both logical layouts remain the same.
 */
template <libewald::detail::TensorArgument Operator, libewald::detail::TensorArgument Source>
LIBEWALD_HOST_DEVICE constexpr auto make_contraction_layout(const Operator& tensor_operator,
                                                            const Source&   source) noexcept
    -> TensorContractionLayout<Operator, Source>
{
    using layout_type = TensorContractionLayout<Operator, Source>;
    layout_type layout;
    layout.operator_offsets =
        libewald::detail::logical_offsets<0, layout_type::operator_type::rank>(tensor_operator);
    layout.source_offsets =
        libewald::detail::logical_offsets<0, layout_type::source_type::rank>(source);
    return layout;
}

/**
 * @brief Contract a tensor operator with all axes of a tensor-valued source.
 *
 * The source axes must match the trailing axes of the operator. They are all
 * contracted, while the operator's leading axes become the result shape. For
 * example, contracting an operator with shape ``(2, 3)`` and a source with
 * shape ``(3)`` produces a result with shape ``(2)``. Scalar tensors have no
 * axes, so contracting two scalars is ordinary multiplication.
 *
 * Both arguments may independently be owning ``Tensor`` or ``AlignedTensor``
 * values, or possibly strided ``TensorView`` values. The result always owns
 * naturally aligned, contiguous storage. The inputs are only read and may
 * refer to overlapping storage; the newly created result cannot alias them.
 *
 * @tparam Operator Owning tensor or tensor view representing the operator.
 * @tparam Source Owning tensor or tensor view representing the source.
 * @param tensor_operator Tensor-like object representing a linear operator.
 * @param source Tensor-like object to which the operator is applied.
 * @return Naturally aligned tensor containing the contracted result.
 *
 * The result element type is the product type of the two input element types.
 * This permits, for example, a real operator to act on a complex source.
 */
template <libewald::detail::TensorArgument Operator, libewald::detail::TensorArgument Source>
    requires(Operator::rank >= Source::rank)
[[nodiscard]] LIBEWALD_HOST_DEVICE auto contract(const Operator& tensor_operator,
                                                 const Source&   source)
{
    using operator_type = std::remove_cvref_t<Operator>;
    using source_type   = std::remove_cvref_t<Source>;
    static_assert(libewald::detail::contraction_extents_match<operator_type, source_type>(),
                  "The source shape must match the operator's trailing axes");

    using result_element =
        std::remove_cvref_t<decltype(std::declval<typename operator_type::value_type>() *
                                     std::declval<typename source_type::value_type>())>;
    constexpr std::size_t result_rank = operator_type::rank - source_type::rank;
    using result_type =
        decltype(libewald::detail::contraction_result_type<result_element, operator_type>(
            std::make_index_sequence<result_rank>{}));

    result_type result;
    const auto* operator_data = tensor_operator.data();
    const auto* source_data   = source.data();
    auto*       result_data   = result.data();

    if (libewald::detail::is_contiguous(tensor_operator) && libewald::detail::is_contiguous(source))
    {
        for (std::size_t output = 0; output < result_type::size; ++output)
        {
            for (std::size_t input = 0; input < source_type::size; ++input)
            {
                result_data[output] +=
                    operator_data[output * source_type::size + input] * source_data[input];
            }
        }
        return result;
    }

    const auto operator_output_offsets =
        libewald::detail::logical_offsets<0, result_rank>(tensor_operator);
    const auto operator_input_offsets =
        libewald::detail::logical_offsets<result_rank, source_type::rank>(tensor_operator);
    const auto source_offsets = libewald::detail::logical_offsets<0, source_type::rank>(source);

    for (std::size_t output = 0; output < result_type::size; ++output)
    {
        for (std::size_t input = 0; input < source_type::size; ++input)
        {
            result_data[output] +=
                operator_data[operator_output_offsets[output] + operator_input_offsets[input]] *
                source_data[source_offsets[input]];
        }
    }
    return result;
}

/**
 * @brief Contract tensors using offsets prepared for repeated evaluation.
 *
 * The layout must have been created from tensors with the same logical shapes
 * and strides as ``tensor_operator`` and ``source``. Unlike the ordinary
 * overload, this function performs no contiguity checks and does not compute
 * offsets. This is useful when the same field layout is contracted many times.
 *
 * @tparam Operator Owning tensor or tensor view representing the operator.
 * @tparam Source Owning tensor or tensor view representing the source.
 * @param tensor_operator Tensor-like object representing a linear operator.
 * @param source Tensor-like object to which the operator is applied.
 * @param layout Previously prepared storage offsets for both arguments.
 * @return Naturally aligned tensor containing the contracted result.
 */
template <libewald::detail::TensorArgument Operator, libewald::detail::TensorArgument Source>
    requires(Operator::rank >= Source::rank)
[[nodiscard]] LIBEWALD_HOST_DEVICE auto contract(
    const Operator&                                  tensor_operator,
    const Source&                                    source,
    const TensorContractionLayout<Operator, Source>& layout)
{
    using operator_type = std::remove_cvref_t<Operator>;
    using source_type   = std::remove_cvref_t<Source>;
    static_assert(libewald::detail::contraction_extents_match<operator_type, source_type>(),
                  "The source shape must match the operator's trailing axes");

    using result_element =
        std::remove_cvref_t<decltype(std::declval<typename operator_type::value_type>() *
                                     std::declval<typename source_type::value_type>())>;
    constexpr std::size_t result_rank = operator_type::rank - source_type::rank;
    using result_type =
        decltype(libewald::detail::contraction_result_type<result_element, operator_type>(
            std::make_index_sequence<result_rank>{}));

    result_type result;
    const auto* operator_data = tensor_operator.data();
    const auto* source_data   = source.data();
    auto*       result_data   = result.data();
    for (std::size_t output = 0; output < result_type::size; ++output)
    {
        for (std::size_t input = 0; input < source_type::size; ++input)
        {
            result_data[output] +=
                operator_data[layout.operator_offsets[output * source_type::size + input]] *
                source_data[layout.source_offsets[input]];
        }
    }
    return result;
}

}  // namespace libewald
