#pragma once

/**
 * @file ewald/spatial_derivatives.hpp
 * @brief Evaluate a field and its spatial derivatives together.
 *
 * SpatialDerivativeBundle wraps an existing kernel. For example, requesting
 * two additional derivatives gives the field F, its first derivatives, and
 * its second derivatives. Mixed derivatives such as xy and yx share storage
 * because the supported kernels have commuting spatial derivatives.
 * The source moments and their representation do not change.
 *
 * A "channel" means one derivative slot: F, its x derivative, its y derivative,
 * and so on. Order zero is the slot for F itself. An ordinary vector result
 * has these slots for each vector component. A fully symmetric result shares
 * entries between field components as well, so its storage size is not simply
 * the number of field components times the number of derivative slots.
 *
 * The wrapper uses analytic derivative kernels supplied by the base kernel;
 * it does not estimate derivatives by moving particles or finite differences.
 * Evaluating these quantities together allows shared work: real-space kernels
 * can reuse radial derivatives, and PME can reuse the forward source transform.
 * The output fields still require inverse transforms.
 *
 * There are two result layouts. SpatialDerivativeLayout appends a derivative
 * axis to the base field shape. SymmetricDerivativeLayout packs all field and
 * derivative indices together when the kernel declares that they are fully
 * symmetric. See SpatialDerivativeBundle for examples and use its
 * `result_layout` alias to select the matching indexing helper.
 */

#include <array>
#include <concepts>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/symmetric_cartesian.hpp>
#include <libewald/core/tensor.hpp>
#include <libewald/detail/kernel_contraction.hpp>
#include <libewald/detail/mesh/prepared_operator.hpp>
#include <type_traits>
#include <utility>

namespace libewald
{
namespace detail::spatial_derivative
{
/** @brief Store operators of different types in their derivative-order sequence.
 * @tparam Values Types of the stored operators, one type per entry.
 *
 * Different derivative orders can produce different operator types, so an
 * ordinary array cannot hold them. This small tuple-like container provides
 * storage and access usable by both CPU and GPU code. Each node owns one
 * value and the remaining nodes; it does not hold references to its inputs.
 */
template <class... Values>
struct ValuePack;

/// Empty end of the operator list; also represents a pack with no entries.
template <>
struct ValuePack<>
{
};

/// One owned operator followed by the remaining operators in the list.
template <class Head, class... Tail>
struct ValuePack<Head, Tail...>
{
    Head               head;  ///< Operator at this position in the list.
    ValuePack<Tail...> tail;  ///< Remaining operators, in their original order.
};

/** @brief Access one operator without copying the pack.
 * @tparam Index Zero-based position, known at compile time.
 * @param values Pack whose entry is requested.
 * @return Mutable reference to the entry at Index.
 * @pre Index is less than the number of entries. An out-of-range index fails
 *      to compile because the empty end node has no matching get() overload.
 */
template <std::size_t Index, class Head, class... Tail>
LIBEWALD_HOST_DEVICE decltype(auto) get(ValuePack<Head, Tail...>& values) noexcept
{
    if constexpr (Index == 0)
        return (values.head);
    else
        return get<Index - 1>(values.tail);
}

/** @brief Access one operator without copying the pack.
 * @tparam Index Zero-based position, known at compile time.
 * @param values Pack whose entry is requested.
 * @return Const reference to the entry at Index.
 * @pre Index is less than the number of entries. An out-of-range index fails
 *      to compile because the empty end node has no matching get() overload.
 */
template <std::size_t Index, class Head, class... Tail>
LIBEWALD_HOST_DEVICE decltype(auto) get(const ValuePack<Head, Tail...>& values) noexcept
{
    if constexpr (Index == 0)
        return (values.head);
    else
        return get<Index - 1>(values.tail);
}

/** @brief Number of distinct derivatives of exactly Order in three dimensions.
 * @tparam Order Number of spatial differentiations.
 *
 * Counts x/y/z combinations without counting permutations separately. Order
 * two has six entries: xx, xy, xz, yy, yz, zz. Order zero has one: the field.
 */
template <std::size_t Order>
inline constexpr std::size_t component_count = (Order + 1) * (Order + 2) / 2;

/** @brief Count derivative slots from order zero through MaxOrder inclusive.
 * @tparam MaxOrder Highest additional derivative order to include.
 * @return Sum of component_count for those orders: for MaxOrder=2, 1+3+6=10.
 *
 * A channel is a derivative slot, not a Cartesian field component. For an
 * ordinary vector result, each of its three components has this many slots.
 */
template <std::size_t MaxOrder>
consteval std::size_t channel_count() noexcept
{
    std::size_t result = 0;
    for (std::size_t order = 0; order <= MaxOrder; ++order) result += (order + 1) * (order + 2) / 2;
    return result;
}

/// Compile-time value of channel_count(), used when declaring tensor shapes.
template <std::size_t MaxOrder>
inline constexpr std::size_t total_channel_count = channel_count<MaxOrder>();

/** @brief Find where one derivative order starts on the derivative-slot axis.
 * @tparam Order Additional derivative order whose first slot is requested.
 * @return Number of slots in lower orders: 0 for the field, 1 for first
 *         derivatives, and 4 for second derivatives.
 */
template <std::size_t Order>
consteval std::size_t channel_offset() noexcept
{
    std::size_t result = 0;
    for (std::size_t order = 0; order < Order; ++order) result += (order + 1) * (order + 2) / 2;
    return result;
}

/** @brief Count x, y, and z indices without recording their permutations.
 * For example, {2, 1, 0} represents xxy, xyx, and yxx with the same counts.
 * Used internally for both derivative indices and symmetric field indices.
 */
struct MultiIndex
{
    std::size_t x;  ///< Number of x indices.
    std::size_t y;  ///< Number of y indices.
    std::size_t z;  ///< Number of z indices.
};

/** @brief Decode a position within one derivative order into axis counts.
 * @param order Total number of indices (x + y + z).
 * @param local Zero-based position within this order, not within the whole bundle.
 * @return Axis counts; for order=2, local=1 gives {1, 1, 0}, meaning xy.
 * @pre local is less than (order+1)*(order+2)/2. An invalid position falls
 *      through to {0, 0, 0}; that is not a distinguishable error indicator.
 *
 * Entries have decreasing x counts, then decreasing y counts: at order two,
 * xx, xy, xz, yy, yz, zz. This defines the packing used throughout this file.
 */
LIBEWALD_HOST_DEVICE constexpr MultiIndex component_index(std::size_t order,
                                                          std::size_t local) noexcept
{
    std::size_t current = 0;
    // Descending x/y gives the conventional order xx, xy, xz, yy, yz, zz.
    for (std::size_t x = order + 1; x-- > 0;)
        for (std::size_t y = order - x + 1; y-- > 0;)
        {
            const std::size_t z = order - x - y;
            if (current == local) return {x, y, z};
            ++current;
        }
    return {};
}

/** @brief Decode a derivative slot spanning all included orders.
 * @tparam MaxOrder Highest derivative order represented by the slots.
 * @param channel Zero-based slot in [F, x, y, z, xx, xy, ...].
 * @return Counts of derivatives along each axis; slot 5 is {1, 1, 0}.
 * @pre channel is less than total_channel_count<MaxOrder>. Invalid inputs
 *      return {0, 0, 0}, which also identifies the valid field slot.
 */
template <std::size_t MaxOrder>
LIBEWALD_HOST_DEVICE constexpr MultiIndex channel_index(std::size_t channel) noexcept
{
    for (std::size_t order = 0; order <= MaxOrder; ++order)
    {
        const std::size_t count = (order + 1) * (order + 2) / 2;
        if (channel < count) return component_index(order, channel);
        channel -= count;
    }
    return {};
}

/** @brief Find the number of derivatives represented by a slot.
 * @tparam MaxOrder Highest derivative order represented by the slots.
 * @param channel Zero-based derivative slot, including the field at slot zero.
 * @return Derivative order, for example 2 for the xy slot.
 * @pre channel is less than total_channel_count<MaxOrder>. This internal helper
 *      returns zero on invalid input; the public layout checks bounds separately.
 */
template <std::size_t MaxOrder>
LIBEWALD_HOST_DEVICE constexpr std::size_t channel_order(std::size_t channel) noexcept
{
    for (std::size_t order = 0; order <= MaxOrder; ++order)
    {
        const std::size_t count = (order + 1) * (order + 2) / 2;
        if (channel < count) return order;
        channel -= count;
    }
    return 0;
}

/** @brief Count entries in Order full Cartesian axes, each of length three.
 * @tparam Order Number of axes; zero gives one entry.
 * @return 3 raised to Order. Used to step past all derivative entries of one
 *         base field component before redundant permutations are removed.
 */
template <std::size_t Order>
LIBEWALD_HOST_DEVICE constexpr std::size_t power_of_three() noexcept
{
    std::size_t result = 1;
    for (std::size_t i = 0; i < Order; ++i) result *= 3;
    return result;
}

/** @brief Locate one representative entry in a full Cartesian tensor.
 * @param index Counts of x, y, and z indices; their sum is the tensor rank.
 * @return Row-major flat index of the ordered tuple x...x y...y z...z,
 *         using axis labels x=0, y=1, z=2. For xy, the index is 1; for yz, 5.
 *
 * This selects one entry from equal permutations when packing derivatives.
 * The result is a full-tensor index, not an index into symmetric packed storage.
 */
LIBEWALD_HOST_DEVICE constexpr std::size_t ordered_component_index(MultiIndex index) noexcept
{
    std::size_t result = 0;
    for (std::size_t i = 0; i < index.x; ++i) result = result * 3;
    for (std::size_t i = 0; i < index.y; ++i) result = result * 3 + 1;
    for (std::size_t i = 0; i < index.z; ++i) result = result * 3 + 2;
    return result;
}

/** @brief Describe the tensor type obtained by adding a derivative-slot axis.
 * @tparam BaseResult Tensor type for the base field.
 * @tparam Channels Length of the new final axis.
 * @tparam Axes All base axis indices, from zero through BaseResult::rank-1.
 *
 * The unnamed argument supplies those axis indices at compile time. This
 * function is declared only: decltype reads its return type without calling
 * it. For a base shape (3) and Channels=10, the described shape is (3, 10).
 */
template <class BaseResult, std::size_t Channels, std::size_t... Axes>
auto append_channel_axis(std::index_sequence<Axes...>)
    -> Tensor<typename BaseResult::value_type, BaseResult::extents[Axes]..., Channels>;

/// BaseResult tensor shape with a final axis of Channels derivative slots.
template <class BaseResult, std::size_t Channels>
using appended_result_t = decltype(append_channel_axis<BaseResult, Channels>(
    std::make_index_sequence<BaseResult::rank>{}));

/** @brief Select the kernel type that supplies Order additional derivatives.
 * @tparam Kernel Base kernel, used unchanged for order zero.
 * @tparam Order Number of additional derivatives.
 *
 * The last template parameter enables the positive-order specialization only
 * when the kernel declares the requested derivative type. The primary template
 * has no definition: unsupported requests do not produce a usable type.
 */
template <class Kernel, std::size_t Order, class = void>
struct derivative_kernel_selector;

/// Order zero means the original kernel, with no derivative factory needed.
template <class Kernel>
struct derivative_kernel_selector<Kernel, 0>
{
    using type = Kernel;
};

/// Use the additional derivative kernel type advertised by the base kernel.
template <class Kernel, std::size_t Order>
struct derivative_kernel_selector<
    Kernel,
    Order,
    std::void_t<typename Kernel::template spatial_derivative_kernel<Order>>>
{
    using type = typename Kernel::template spatial_derivative_kernel<Order>;
};

/// Selected kernel type for Order additional derivatives of Kernel.
template <class Kernel, std::size_t Order>
using derivative_kernel_t = typename derivative_kernel_selector<Kernel, Order>::type;

/** @brief Check that a kernel advertises and can construct a derivative kernel.
 * @tparam Kernel Kernel being checked.
 * @tparam Order Additional derivative order; zero needs no factory.
 *
 * For positive orders the factory must be noexcept and return the advertised
 * type exactly. This checks availability only; valid_derivative() also checks
 * the source and result types required to combine orders in a bundle.
 */
template <class Kernel, std::size_t Order>
concept DerivativeProvider = (Order == 0) || requires(const Kernel& kernel) {
    typename Kernel::template spatial_derivative_kernel<Order>;
    {
        kernel.template spatial_derivative<Order>()
    } noexcept -> std::same_as<derivative_kernel_t<Kernel, Order>>;
};

/** @brief Check the unpacked shape of an ordinary derivative result.
 * @tparam Base Base field tensor type, not a kernel type.
 * @tparam Derivative Tensor type produced by its derivative kernel.
 * @tparam Order Number of additional spatial derivatives.
 * @return Whether Derivative preserves the base axes and appends Order axes
 *         of length three, with the expected total size.
 *
 * For a vector and Order=2, the expected shape is (3, 3, 3). The bundle later
 * selects the distinct derivatives to give (3, 6) for this order's block.
 * Fully symmetric packed results are checked separately in valid_derivative().
 */
template <class Base, class Derivative, std::size_t Order>
consteval bool derivative_result_layout() noexcept
{
    if constexpr (Derivative::rank != Base::rank + Order)
        return false;
    else
    {
        for (std::size_t axis = 0; axis < Base::rank; ++axis)
            if (Derivative::extents[axis] != Base::extents[axis]) return false;
        for (std::size_t axis = Base::rank; axis < Derivative::rank; ++axis)
            if (Derivative::extents[axis] != 3) return false;
        return Derivative::size == Base::size * power_of_three<Order>();
    }
}

/** @brief Read the kernel's declaration of symmetry across all result indices.
 * A declared value is the base tensor rank, including zero for a potential.
 * An absent declaration selects the ordinary layout
 * with a separate derivative axis. This trait trusts the kernel's declaration;
 * it does not establish symmetry from the numerical values.
 */
template <class Kernel>
inline constexpr std::size_t symmetric_rank = []
{
    if constexpr (requires { Kernel::symmetric_result_rank; })
        return Kernel::symmetric_result_rank;
    else
        return std::numeric_limits<std::size_t>::max();
}();

/** @brief Find the start of one order in a fully symmetric bundle result.
 * @tparam BaseRank Rank of the base field tensor.
 * @tparam Order Number of additional derivatives in the requested block.
 * @return Total packed size of ranks BaseRank through BaseRank+Order-1.
 *         For BaseRank=1, orders 0, 1, 2 start at offsets 0, 3, 9.
 *
 * Passing one beyond the last derivative order gives the entire bundle size.
 */
template <std::size_t BaseRank, std::size_t Order>
consteval std::size_t symmetric_offset() noexcept
{
    std::size_t offset = 0;
    if constexpr (Order > 0)
        for (std::size_t d = 0; d < Order; ++d)
            offset += (BaseRank + d + 1) * (BaseRank + d + 2) / 2;
    return offset;
}

/** @brief Choose storage for a field and derivatives through MaxOrder.
 * Ordinary kernels keep the base shape and append derivative slots. Kernels
 * declaring symmetric_result_rank use one flat axis containing successive
 * packed field ranks. The source representation does not affect this choice.
 */
template <class Kernel, std::size_t MaxOrder>
using bundle_result_t = std::conditional_t<
    symmetric_rank<Kernel> == std::numeric_limits<std::size_t>::max(),
    appended_result_t<typename Kernel::result_type, total_channel_count<MaxOrder>>,
    Tensor<typename Kernel::result_type::value_type,
           symmetric_offset<(symmetric_rank<Kernel> == std::numeric_limits<std::size_t>::max()
                                 ? 0
                                 : symmetric_rank<Kernel>),
                            MaxOrder + 1>()>>;

/** @brief Check whether one derivative order fits the bundle's conventions.
 * @tparam Kernel Base kernel whose source, coordinates, and context are retained.
 * @tparam Order Additional derivative order to check.
 * @return Whether the derivative is an Ewald kernel with matching input types
 *         and the required ordinary or fully symmetric result layout.
 *
 * This is a type/layout check, not a test of the derivative's mathematical
 * correctness. It is used by the public SpatialDerivativeProvider constraint.
 */
template <class Kernel, std::size_t Order>
consteval bool valid_derivative() noexcept
{
    if constexpr (!EwaldKernel<Kernel> || !DerivativeProvider<Kernel, Order>)
        return false;
    else
    {
        using Derivative = derivative_kernel_t<Kernel, Order>;
        return EwaldKernel<Derivative> &&
               std::same_as<typename Derivative::coordinate_type,
                            typename Kernel::coordinate_type> &&
               std::same_as<typename Derivative::source_type, typename Kernel::source_type> &&
               std::same_as<typename Derivative::zero_mode_context_type,
                            typename Kernel::zero_mode_context_type> &&
               ([] {
                   if constexpr (symmetric_rank<Kernel> != std::numeric_limits<std::size_t>::max())
                       return symmetric_rank<Derivative> == symmetric_rank<Kernel> + Order &&
                              Derivative::result_type::size ==
                                  component_count<symmetric_rank<Kernel> + Order>;
                   else
                       return derivative_result_layout<typename Kernel::result_type,
                                                       typename Derivative::result_type,
                                                       Order>();
               }());
    }
}

/** @brief Require compatible derivative kernels for every listed order.
 * @tparam Kernel Base kernel being checked.
 * @tparam Orders Additional derivative orders carried by the unnamed argument.
 * @return True only if valid_derivative() succeeds for every order.
 *
 * The compile-time list lets the bundle check all requested orders together.
 */
template <class Kernel, std::size_t... Orders>
consteval bool valid_derivative_sequence(std::index_sequence<Orders...>) noexcept
{
    return (valid_derivative<Kernel, Orders>() && ...);
}

/** @brief Describe the pack of real-space operator types for the listed orders.
 * @tparam Kernel Base kernel providing the additional derivative kernels.
 * @tparam Orders Derivative orders, supplied by the unnamed compile-time list.
 *
 * Declaration only: decltype obtains the pack type without calling a function
 * or constructing operators. The pack preserves the supplied order sequence.
 */
template <class Kernel, std::size_t... Orders>
auto real_operator_pack_type(std::index_sequence<Orders...>)
    -> ValuePack<typename derivative_kernel_t<Kernel, Orders>::real_space_operator_type...>;

/** @brief Describe the pack of self operator types for the listed orders.
 * @tparam Kernel Base kernel providing the additional derivative kernels.
 * @tparam Orders Derivative orders, supplied by the unnamed compile-time list.
 *
 * Declaration only: decltype obtains the pack type without calling a function
 * or constructing operators. The pack preserves the supplied order sequence.
 */
template <class Kernel, std::size_t... Orders>
auto self_operator_pack_type(std::index_sequence<Orders...>)
    -> ValuePack<typename derivative_kernel_t<Kernel, Orders>::self_operator_type...>;

/** @brief Write one order's field values into their bundle result positions.
 * @tparam Result Destination tensor type for the complete bundle.
 * @tparam MaxOrder Highest additional derivative order in that bundle.
 * @tparam Order Additional derivative order supplied by value.
 * @tparam BaseRank Positive base field rank for fully symmetric packing;
 *         zero selects a separate derivative-slot axis.
 * @param packed Destination result. Only entries for Order are written.
 * @param value Result of the corresponding derivative kernel's contraction,
 *        or its zero-mode result, in that kernel's native tensor layout.
 * @pre Order is at most MaxOrder. Both tensors have the matching contiguous
 *      layouts selected and checked for the bundle.
 *
 * Fully symmetric input is already packed and is copied into its rank block.
 * Ordinary input has full trailing Cartesian derivative axes; select one
 * representative of each equal permutation, e.g. xy rather than both xy and
 * yx. No averaging or multiplicity factors are applied. Other orders in the
 * destination are left untouched so successive calls can assemble the result.
 */
template <class Result,
          std::size_t MaxOrder,
          std::size_t Order,
          std::size_t BaseRank = std::numeric_limits<std::size_t>::max()>
LIBEWALD_HOST_DEVICE void pack_derivative(Result& packed, const auto& value) noexcept
{
    if constexpr (BaseRank != std::numeric_limits<std::size_t>::max())
    {
        constexpr auto offset = symmetric_offset<BaseRank, Order>();
        for (std::size_t i = 0; i < component_count<BaseRank + Order>; ++i)
            packed.data()[offset + i] = value.data()[i];
    }
    else
    {
        constexpr std::size_t channels = total_channel_count<MaxOrder>;
        constexpr std::size_t offset   = channel_offset<Order>();
        for (std::size_t component = 0; component < Result::size / channels; ++component)
        {
            for (std::size_t local = 0; local < component_count<Order>; ++local)
            {
                const auto indices = component_index(Order, local);
                const auto source_component =
                    component * power_of_three<Order>() + ordered_component_index(indices);
                packed.data()[component * channels + offset + local] =
                    value.data()[source_component];
            }
        }
    }
}

/** @brief Reuse a base Fourier operator with one real multiplier per derivative.
 * @tparam BaseComponent Type of one real-valued part of the base operator.
 * @tparam Real Scalar type for the multipliers.
 * @tparam Channels Number of derivative slots, including the base field.
 *
 * One of these objects forms each part of the bundle's split complex operator.
 * Contract operator_value with the source once, then multiply by the stored
 * factors to obtain derivative values. reciprocal_space_impl() supplies the
 * powers of wavevector components and the signs from powers of i; the factors
 * themselves are real. This avoids storing a full base operator for every slot.
 */
template <class BaseComponent, class Real, std::size_t Channels>
struct ReciprocalComponent
{
    BaseComponent              operator_value{};  ///< Base operator part to contract with a source.
    std::array<Real, Channels> factors{};  ///< Signed wavevector products, one per derivative slot.
};

/** @brief Obtain the type of one real-valued part of a Fourier operator.
 * @tparam Base Base kernel type.
 * @tparam Split Whether its reciprocal operator stores real and imaginary parts
 *         separately; normally inferred from that operator type.
 *
 * An ordinary operator is treated as entirely real and used directly. A split
 * complex operator instead supplies its common real/imaginary component type.
 */
template <class Base,
          bool Split = SplitComplexOperatorType<typename Base::reciprocal_space_operator_type>>
struct base_reciprocal_component
{
    using type = typename Base::reciprocal_space_operator_type;
};

/// Extract the shared component type from a split complex Fourier operator.
template <class Base>
struct base_reciprocal_component<Base, true>
{
    using type = split_complex_operator_component_t<typename Base::reciprocal_space_operator_type>;
};

/// Real-valued component type selected by base_reciprocal_component.
template <class Base>
using base_reciprocal_component_t = typename base_reciprocal_component<Base>::type;

/// Whether the base kernel declares a real Fourier part; ordinary operators
/// are considered real. Used to omit contributions absent by construction.
template <class Base>
inline constexpr bool base_has_real_part = []
{
    if constexpr (SplitComplexOperatorType<typename Base::reciprocal_space_operator_type>)
        return Base::reciprocal_space_operator_type::has_real_part;
    else
        return true;
}();

/// Whether the base kernel declares an imaginary Fourier part; ordinary
/// operators have none. This is a type property, not a test at a particular k.
template <class Base>
inline constexpr bool base_has_imaginary_part = []
{
    if constexpr (SplitComplexOperatorType<typename Base::reciprocal_space_operator_type>)
        return Base::reciprocal_space_operator_type::has_imaginary_part;
    else
        return false;
}();

}  // namespace detail::spatial_derivative

namespace spatial_derivative_detail = detail::spatial_derivative;

/** @brief How many times to differentiate along each Cartesian axis.
 *
 * `{2, 1, 0}` means differentiate twice with respect to x and once with
 * respect to y. `{0, 0, 0}` selects the unchanged field. These numbers are
 * derivative counts, not coordinates or axis labels. The order of taking
 * derivatives does not matter for the kernels supported here.
 */
struct SpatialDerivativeIndex
{
    std::size_t x;  ///< Number of x derivatives.
    std::size_t y;  ///< Number of y derivatives.
    std::size_t z;  ///< Number of z derivatives.

    LIBEWALD_HOST_DEVICE constexpr bool operator==(const SpatialDerivativeIndex&) const noexcept =
        default;
};

/** @brief Locate derivatives on the final axis of an ordinary bundle result.
 * @tparam MaxOrder Highest number of additional spatial derivatives.
 *
 * A channel is one slot on this axis. Through order two the slots are
 * `[F, x, y, z, xx, xy, xz, yy, yz, zz]`, where x means the x derivative
 * of F. Each base field component has its own copy of this axis.
 *
 * For example, a vector field with two additional derivatives has shape
 * `(3, 10)`. `channel_for({1, 1, 0})` returns 5, so `result(0, 5)` is
 * the xy derivative of the first vector component. Use the bundle's
 * `result_layout` alias: fully symmetric kernels use a different layout.
 */
template <std::size_t MaxOrder>
struct SpatialDerivativeLayout
{
    static constexpr std::size_t channel_count =
        detail::spatial_derivative::total_channel_count<MaxOrder>;
    /// Sentinel returned when a requested derivative or channel is out of range.
    static constexpr std::size_t invalid_channel = channel_count;

    /** @brief Decode a derivative slot into x, y, and z derivative counts.
     * @param channel Slot on the result's final axis, starting at zero.
     * @return Counts identifying the derivative; slot zero gives `{0, 0, 0}`.
     * @pre `channel < channel_count`. This function does not check the bound.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE static constexpr SpatialDerivativeIndex channel_index(
        std::size_t channel) noexcept
    {
        const auto index = detail::spatial_derivative::channel_index<MaxOrder>(channel);
        return {index.x, index.y, index.z};
    }

    /** @brief Return how many derivatives a slot represents.
     * @param channel Slot on the result's final axis, starting at zero.
     * @return Sum of the x, y, and z derivative counts, or `invalid_channel`
     *         if the slot is out of range.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE static constexpr std::size_t channel_order(
        std::size_t channel) noexcept
    {
        if (channel >= channel_count) return invalid_channel;
        return detail::spatial_derivative::channel_order<MaxOrder>(channel);
    }

    /**
     * @brief Find the slot for a requested derivative.
     * @param index Number of derivatives along each Cartesian axis.
     * @return Slot on the final axis, or `invalid_channel` if the total
     *         derivative order exceeds `MaxOrder`.
     *
     * ``{x, y, z}`` contains the number of derivatives with respect to each
     * Cartesian axis.  For example, ``{2, 0, 0}`` selects ``xx`` and
     * ``{1, 1, 0}`` selects ``xy``.  The result is ``invalid_channel`` when
     * ``x + y + z`` exceeds ``MaxOrder``.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE static constexpr std::size_t channel_for(
        SpatialDerivativeIndex index) noexcept
    {
        const std::size_t order = index.x + index.y + index.z;
        if (order > MaxOrder) return invalid_channel;

        // The channel order enumerates x in descending order, then y in
        // descending order.  Count the entries preceding the requested pair.
        const std::size_t remainder = order - index.x;
        const std::size_t before_x  = remainder * (remainder + 1) / 2;
        const std::size_t local     = before_x + remainder - index.y;
        std::size_t       offset    = 0;
        for (std::size_t lower_order = 0; lower_order < order; ++lower_order)
            offset += (lower_order + 1) * (lower_order + 2) / 2;
        return offset + local;
    }
};

/** @brief Locate components when field and derivative indices share symmetry.
 * @tparam BaseRank Number of Cartesian indices in the base field tensor.
 * @tparam MaxOrder Highest number of additional spatial derivatives.
 *
 * Results use one flat axis: the base field first, then its first derivatives,
 * then its second derivatives, and so on. Each block stores only distinct
 * Cartesian components, ordered x before y before z (rank two: xx, xy, xz,
 * yy, yz, zz). Values are ordinary tensor entries, with no multiplicity weights.
 *
 * For a vector field through two additional derivatives, the blocks contain
 * 3, 6, and 10 values: 19 in total. The y derivative of F_x and the x
 * derivative of F_y share one entry. This layout is only valid when the
 * kernel declares symmetry between field indices and derivative indices.
 */
template <std::size_t BaseRank, std::size_t MaxOrder>
struct SymmetricDerivativeLayout
{
    static constexpr std::size_t component_count =
        detail::spatial_derivative::symmetric_offset<BaseRank, MaxOrder + 1>();

    /// First flat result index for additional derivative order Order.
    /// Orders zero through MaxOrder select blocks; MaxOrder + 1 gives the end.
    template <std::size_t Order>
    static constexpr std::size_t offset =
        detail::spatial_derivative::symmetric_offset<BaseRank, Order>();

    /** @brief Find the flat result index for a field component and derivative.
     * @param base_cartesian Base field component as a full Cartesian flat index,
     *        not a packed index. Axis labels x, y, z are digits 0, 1, 2 in
     *        base three: for rank two, xx=0, xy=1, xz=2, yx=3, and so on.
     * @param derivative Number of additional derivatives along each axis.
     * @return Index into the bundle's one-dimensional result tensor.
     * @pre `base_cartesian < 3^BaseRank` and the sum of derivative counts
     *      is at most MaxOrder. Both conditions are checked by assertions.
     *
     * For `SymmetricDerivativeLayout<1, 2>`, both `component_for(0, {0, 1, 0})`
     * and `component_for(1, {1, 0, 0})` return 4: dF_x/dy equals dF_y/dx.
     */
    LIBEWALD_HOST_DEVICE static constexpr std::size_t component_for(
        std::size_t base_cartesian, SpatialDerivativeIndex derivative) noexcept
    {
        const auto order = derivative.x + derivative.y + derivative.z;
        assert(order <= MaxOrder);
        std::array<std::size_t, 3> counts{derivative.x, derivative.y, derivative.z};
        for (std::size_t i = 0; i < BaseRank; ++i)
        {
            ++counts[base_cartesian % 3];
            base_cartesian /= 3;
        }
        assert(base_cartesian == 0);
        std::size_t start = 0;
        for (std::size_t d = 0; d < order; ++d)
            start += (BaseRank + d + 1) * (BaseRank + d + 2) / 2;
        const auto remainder = counts[1] + counts[2];
        return start + remainder * (remainder + 1) / 2 + counts[2];
    }
};

/** @brief Whether a kernel supplies compatible analytic spatial derivatives.
 *
 * A participating kernel provides a ``spatial_derivative_kernel<Order>`` type
 * and a ``spatial_derivative<Order>()`` factory for every positive order through
 * ``MaxOrder``.  The resulting kernels must satisfy ``EwaldKernel`` and retain
 * compatible coordinate, source, context, and result layouts. Order zero uses
 * the base kernel itself. This checks types and shapes at compile time; it
 * does not generate derivative formulas or verify their mathematics.
 */
template <class Kernel, std::size_t MaxOrder>
concept SpatialDerivativeProvider =
    EwaldKernel<Kernel> && detail::spatial_derivative::valid_derivative_sequence<Kernel>(
                               std::make_index_sequence<MaxOrder + 1>{});

/**
 * @brief Wrap a kernel to return its field and several spatial derivatives together.
 * @tparam Kernel Kernel providing the field and analytic derivative kernels.
 * @tparam MaxDerivativeOrder Number of additional derivatives to include.
 *
 * Pass this wrapper to FieldKernel or PreparedPlan as you would the base
 * kernel. Sources have exactly the same type and meaning as before. Order
 * zero is the supplied kernel's result, even if that kernel already computes
 * a derivative. The wrapper does not convert fields into energies or forces;
 * the application still supplies the appropriate target-moment contractions.
 *
 * Read the output using `result_layout`:
 * - Ordinary kernels append a derivative axis to their result shape. For a
 *   vector field through order two, the shape is `(3, 10)`; the final axis
 *   is `[F, x, y, z, xx, xy, xz, yy, yz, zz]`. For example,
 *   `result(0, result_layout::channel_for({1, 1, 0}))` selects d²F_x/dxdy.
 * - Kernels declaring `symmetric_result_rank` pack field and derivative
 *   indices together. A scalar potential through order two stores 10 entries:
 *   one potential, three gradient components, and six Hessian components.
 *   For a rank-one field through order two, the result has
 *   19 entries: 3 field values, 6 first derivatives, and 10 second derivatives.
 *   `result(result_layout::component_for(0, {1, 1, 0}))` selects d²F_x/dxdy.
 *
 * `result_type::size` is the total number of stored values. `channel_count`
 * counts derivative combinations only, so it is not the packed result size.
 *
 * In Fourier space, derivatives multiply the base operator by products of
 * `i*k_x`, `i*k_y`, and `i*k_z`. In real space, kernels that explicitly support
 * shared preparation reuse their radial calculations across orders; other
 * kernels evaluate each derivative order separately.
 */
template <class Kernel, std::size_t MaxDerivativeOrder>
    requires SpatialDerivativeProvider<Kernel, MaxDerivativeOrder>
class SpatialDerivativeBundle
{
   public:
    using scalar_type      = typename Kernel::coordinate_type::value_type;
    using coordinate_type  = typename Kernel::coordinate_type;
    using source_type      = typename Kernel::source_type;
    using base_result_type = typename Kernel::result_type;
    /// Number of derivative slots (F, x, y, z, ...), not total stored values.
    /// Use result_type::size for storage size, especially for symmetric results.
    static constexpr std::size_t channel_count =
        SpatialDerivativeLayout<MaxDerivativeOrder>::channel_count;
    using result_type   = spatial_derivative_detail::bundle_result_t<Kernel, MaxDerivativeOrder>;
    using result_layout = std::conditional_t<
        spatial_derivative_detail::symmetric_rank<Kernel> !=
            std::numeric_limits<std::size_t>::max(),
        SymmetricDerivativeLayout<spatial_derivative_detail::symmetric_rank<Kernel>,
                                  MaxDerivativeOrder>,
        SpatialDerivativeLayout<MaxDerivativeOrder>>;
    using base_component_type = spatial_derivative_detail::base_reciprocal_component_t<Kernel>;
    using reciprocal_component_type = spatial_derivative_detail::
        ReciprocalComponent<base_component_type, scalar_type, channel_count>;
    using reciprocal_space_operator_type =
        SplitComplexOperator<reciprocal_component_type, true, true>;
    using zero_mode_context_type = typename Kernel::zero_mode_context_type;

    /// A bundle is uniform only when every derivative result is uniform.
    [[nodiscard]] LIBEWALD_HOST_DEVICE bool zero_mode_is_uniform() const noexcept
    {
        return [&]<std::size_t... Order>(std::index_sequence<Order...>)
        { return (derivative_kernel<Order>().zero_mode_is_uniform() && ...); }(orders{});
    }

    /// Source extents exposed through the shared static/runtime kernel interface.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto source_shape() const noexcept
    {
        return source_type::extents;
    }
    /// Result extents, preserving packing and wrapper axes.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto result_shape() const noexcept
    {
        return result_type::extents;
    }

   private:
    // Compile-time list 0, 1, ..., MaxDerivativeOrder. Helpers unpack this list
    // to call kernels whose derivative order is a template argument.
    using orders = std::make_index_sequence<MaxDerivativeOrder + 1>;
    using real_space_operator_pack_type =
        decltype(spatial_derivative_detail::real_operator_pack_type<Kernel>(orders{}));
    using self_operator_pack_type =
        decltype(spatial_derivative_detail::self_operator_pack_type<Kernel>(orders{}));

    template <std::size_t Order>
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto derivative_kernel() const noexcept
        -> spatial_derivative_detail::derivative_kernel_t<Kernel, Order>
    {
        if constexpr (Order == 0)
            return kernel_;
        else
            return kernel_.template spatial_derivative<Order>();
    }

    /** @brief Build one real-space operator for each derivative order.
     * @param displacement Same pair displacement passed to real_space().
     * @return Operators for those orders, stored together for later contraction.
     *
     * real_space() is the public entry point. This private helper exists to
     * unpack its list of orders into the template arguments `Order...`.
     * The unnamed second argument is that compile-time list, including zero
     * for the base field. Only its type is needed; it carries no runtime data.
     * For orders 0, 1, and 2, the expression ending in `...` below expands
     * into three calls, one to each derivative kernel. A runtime loop cannot
     * supply these template arguments, and the operators can have different
     * types. The two functions are stages of one evaluation, not two separate
     * evaluations of the interaction.
     *
     * If the base kernel explicitly supports shared preparation, prepare the
     * radial calculations once and reuse them for all orders. Otherwise call
     * each derivative kernel's real_space() separately.
     */
    template <std::size_t... Order>
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto real_space_impl(
        const coordinate_type& displacement, std::index_sequence<Order...>) const noexcept
        -> real_space_operator_pack_type
    {
        // The exact-type opt-in prevents an inherited Coulomb preparation from
        // bypassing a derived kernel's real_space override (for example damping).
        if constexpr (requires {
                          requires std::same_as<Kernel,
                                                typename Kernel::real_space_preparation_kernel>;
                      })
        {
            const auto prepared =
                kernel_.template prepare_real_space<MaxDerivativeOrder>(displacement);
            real_space_operator_pack_type result;
            (derivative_kernel<Order>().real_space_prepared(
                 prepared, detail::kernel_output(spatial_derivative_detail::get<Order>(result))),
             ...);
            return result;
        }
        else
        {
            real_space_operator_pack_type result;
            (derivative_kernel<Order>().real_space(
                 displacement,
                 detail::kernel_output(spatial_derivative_detail::get<Order>(result))),
             ...);
            return result;
        }
    }

    template <std::size_t... Order>
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto self_impl(std::index_sequence<Order...>) const noexcept
        -> self_operator_pack_type
    {
        self_operator_pack_type result;
        (derivative_kernel<Order>().self(
             detail::kernel_output(spatial_derivative_detail::get<Order>(result))),
         ...);
        return result;
    }

    template <std::size_t Order, class OperatorPack, class Source>
    LIBEWALD_HOST_DEVICE void contract_one(result_type&        result,
                                           const OperatorPack& operators,
                                           const Source&       source) const noexcept
    {
        const auto value = detail::contract_with_kernel(
            derivative_kernel<Order>(), spatial_derivative_detail::get<Order>(operators), source);
        spatial_derivative_detail::pack_derivative<
            result_type,
            MaxDerivativeOrder,
            Order,
            spatial_derivative_detail::symmetric_rank<Kernel>>(result, value);
    }

    template <std::size_t... Order, class OperatorPack, class Source>
    LIBEWALD_HOST_DEVICE void contract_pack(result_type&        result,
                                            const OperatorPack& operators,
                                            const Source&       source,
                                            std::index_sequence<Order...>) const noexcept
    {
        (contract_one<Order>(result, operators, source), ...);
    }

    template <std::size_t... Order>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    zero_mode_impl(const zero_mode_context_type& context,
                   std::index_sequence<Order...>,
                   const coordinate_type& position) const noexcept
    {
        result_type result;
        (spatial_derivative_detail::pack_derivative<
             result_type,
             MaxDerivativeOrder,
             Order,
             spatial_derivative_detail::symmetric_rank<Kernel>>(
             result,
             [&]
             {
                 const auto                        k = derivative_kernel<Order>();
                 typename decltype(k)::result_type value;
                 k.zero_mode(context, position, detail::kernel_output(value));
                 return value;
             }()),
         ...);
        return result;
    }

    template <class Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type contract_component(
        const reciprocal_component_type& operator_value, const Source& source) const noexcept
    {
        const auto value =
            detail::contract_with_kernel(kernel_, operator_value.operator_value, source);
        result_type result;
        if constexpr (spatial_derivative_detail::symmetric_rank<Kernel> !=
                      std::numeric_limits<std::size_t>::max())
        {
            // Split a canonical full index into a base field and appended derivatives.
            // No division by k is needed, including on reciprocal coordinate planes.
            constexpr auto mapping = []
            {
                std::array<std::array<std::size_t, 2>, result_type::size> mapping{};
                constexpr auto base_rank = spatial_derivative_detail::symmetric_rank<Kernel>;
                std::size_t    output    = 0;
                for (std::size_t order = 0; order <= MaxDerivativeOrder; ++order)
                    for (std::size_t local = 0;
                         local < (base_rank + order + 1) * (base_rank + order + 2) / 2;
                         ++local)
                    {
                        auto index =
                            spatial_derivative_detail::component_index(base_rank + order, local);
                        std::size_t remaining = base_rank;
                        const auto  x         = index.x < remaining ? index.x : remaining;
                        remaining -= x;
                        const auto y = index.y < remaining ? index.y : remaining;
                        remaining -= y;
                        const auto z = remaining;
                        const auto base_component =
                            SymmetricCartesianLayout<base_rank>::component_for(x, y, z);
                        const auto channel =
                            SpatialDerivativeLayout<MaxDerivativeOrder>::channel_for(
                                {index.x - x, index.y - y, index.z - z});
                        mapping[output++] = {base_component, channel};
                    }
                return mapping;
            }();
            for (std::size_t output = 0; output < result_type::size; ++output)
                result.data()[output] =
                    value.data()[mapping[output][0]] * operator_value.factors[mapping[output][1]];
        }
        else
            for (std::size_t component = 0; component < base_result_type::size; ++component)
                for (std::size_t channel = 0; channel < channel_count; ++channel)
                    result.data()[component * channel_count + channel] =
                        value.data()[component] * operator_value.factors[channel];
        return result;
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE reciprocal_space_operator_type
    reciprocal_space_impl(const coordinate_type& wavevector) const noexcept
    {
        using BaseOperator = typename Kernel::reciprocal_space_operator_type;
        typename Kernel::reciprocal_space_operator_type base;
        kernel_.reciprocal_space(wavevector, detail::kernel_output(base));
        base_component_type base_real{};
        base_component_type base_imaginary{};
        if constexpr (spatial_derivative_detail::base_has_real_part<Kernel>)
        {
            if constexpr (detail::SplitComplexOperatorType<BaseOperator>)
                base_real = base.real;
            else
                base_real = base;
        }
        if constexpr (spatial_derivative_detail::base_has_imaginary_part<Kernel>)
            base_imaginary = base.imaginary;

        reciprocal_space_operator_type result{};
        for (std::size_t channel = 0; channel < channel_count; ++channel)
        {
            const auto index =
                spatial_derivative_detail::channel_index<MaxDerivativeOrder>(channel);
            const auto order =
                spatial_derivative_detail::channel_order<MaxDerivativeOrder>(channel);
            scalar_type factor = scalar_type{1};
            for (std::size_t i = 0; i < index.x; ++i) factor *= wavevector(0);
            for (std::size_t i = 0; i < index.y; ++i) factor *= wavevector(1);
            for (std::size_t i = 0; i < index.z; ++i) factor *= wavevector(2);
            const scalar_type phase_sign = order % 4 < 2 ? scalar_type{1} : -scalar_type{1};
            if (order % 2 == 0)
            {
                if constexpr (spatial_derivative_detail::base_has_real_part<Kernel>)
                {
                    result.real.operator_value   = base_real;
                    result.real.factors[channel] = phase_sign * factor;
                }
                if constexpr (spatial_derivative_detail::base_has_imaginary_part<Kernel>)
                {
                    result.imaginary.operator_value   = base_imaginary;
                    result.imaginary.factors[channel] = phase_sign * factor;
                }
            }
            else
            {
                if constexpr (spatial_derivative_detail::base_has_imaginary_part<Kernel>)
                {
                    result.real.operator_value   = base_imaginary;
                    result.real.factors[channel] = -phase_sign * factor;
                }
                if constexpr (spatial_derivative_detail::base_has_real_part<Kernel>)
                {
                    result.imaginary.operator_value   = base_real;
                    result.imaginary.factors[channel] = phase_sign * factor;
                }
            }
        }
        return result;
    }

    Kernel kernel_;

   public:
    using real_space_operator_type = real_space_operator_pack_type;
    using self_operator_type       = self_operator_pack_type;

    static constexpr std::size_t derivative_order = MaxDerivativeOrder;

    /** @brief Store a base kernel, including its numerical parameters.
     * @param kernel Kernel whose field and additional derivatives are requested.
     */
    explicit SpatialDerivativeBundle(Kernel kernel) noexcept : kernel_(std::move(kernel)) {}

    /// Return the stored base kernel by reference, for inspecting its parameters.
    [[nodiscard]] const Kernel& kernel() const noexcept { return kernel_; }

    /** @brief Build the real-space operators for all requested orders.
     * @param displacement Pair displacement in the base kernel's convention.
     * @param output Destination for one operator per order, to be applied to a source by
     * contract(). These are operators, not field values summed over particles.
     *
     * This public entry point forwards to real_space_impl(), which expands
     * the compile-time list of derivative orders. It does not evaluate any
     * operators itself or repeat the helper's work.
     */
    LIBEWALD_HOST_DEVICE void real_space(
        const coordinate_type&                                      displacement,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, real_space_impl(displacement, orders{}));
    }

    /// Exact-type opt-in for the summation's direct pair-evaluation path.
    using real_space_evaluation_kernel = SpatialDerivativeBundle;

    /** @brief Evaluate and contract a pair without keeping an operator pack alive.
     * Built-in multipoles additionally avoid individual operators and reuse a
     * weighted source across orders. Other kernels retain their own real-space
     * law and contraction, with only one derivative operator alive at a time.
     */
    template <detail::TensorArgument Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    evaluate_real_space(const coordinate_type& displacement, const Source& source) const
    {
        result_type result{};
        const auto  pack = [&]<std::size_t Order>(const auto& value)
        {
            spatial_derivative_detail::pack_derivative<
                result_type,
                MaxDerivativeOrder,
                Order,
                spatial_derivative_detail::symmetric_rank<Kernel>>(result, value);
        };
        if constexpr (requires {
                          requires std::same_as<Kernel,
                                                typename Kernel::real_space_preparation_kernel>;
                      })
        {
            const auto prepared =
                kernel_.template prepare_real_space<MaxDerivativeOrder>(displacement);
            if constexpr (requires {
                              requires std::same_as<Kernel,
                                                    typename Kernel::real_space_contraction_kernel>;
                          })
            {
                const auto prepared_source = kernel_.prepare_real_space_source(source);
                [&]<std::size_t... Order>(std::index_sequence<Order...>)
                {
                    (pack.template operator()<Order>(
                         derivative_kernel<Order>().contract_real_space_prepared(prepared,
                                                                                 prepared_source)),
                     ...);
                }(orders{});
            }
            else
            {
                const auto one = [&]<std::size_t Order>()
                {
                    const auto derivative = derivative_kernel<Order>();
                    typename decltype(derivative)::real_space_operator_type op;
                    derivative.real_space_prepared(prepared, detail::kernel_output(op));
                    pack.template operator()<Order>(
                        detail::contract_with_kernel(derivative, op, source));
                };
                [&]<std::size_t... Order>(std::index_sequence<Order...>)
                { (one.template operator()<Order>(), ...); }(orders{});
            }
        }
        else
        {
            const auto one = [&]<std::size_t Order>()
            {
                const auto    derivative = derivative_kernel<Order>();
                pack.template operator()<Order>(
                    detail::evaluate_real_space_with_kernel(derivative, displacement, source));
            };
            [&]<std::size_t... Order>(std::index_sequence<Order...>)
            { (one.template operator()<Order>(), ...); }(orders{});
        }
        return result;
    }

    /// @brief Preserve explicit opt-in of the base kernel for prepared Fourier factors.
    using reciprocal_preparation_kernel =
        std::conditional_t<detail::PreparedReciprocalKernel<Kernel>, SpatialDerivativeBundle, void>;

    /** @brief Prepare reusable source and field factors for one Fourier mode.
     * @param k Cartesian wavevector in the base kernel's convention.
     * @return Source factors shared by all orders, and field factors in the
     *         bundle's result layout, including each derivative's complex phase.
     *
     * Used by the PME evaluator when the base kernel supports this factorization.
     * This method prepares coefficients; it does not transform grids or evaluate
     * particle fields.
     */
    [[nodiscard]] auto prepare_reciprocal_space(const coordinate_type& k) const noexcept
        requires detail::PreparedReciprocalKernel<Kernel>
    {
        detail::SeparableReciprocalOperator<source_type, result_type> result{};
        result.source = kernel_.prepare_reciprocal_space(k).source;
        [&]<std::size_t... Order>(std::index_sequence<Order...>)
        {
            const auto pack = [&]<std::size_t D>()
            {
                const auto op = derivative_kernel<D>().prepare_reciprocal_space(k);
                spatial_derivative_detail::pack_derivative<
                    result_type,
                    MaxDerivativeOrder,
                    D,
                    spatial_derivative_detail::symmetric_rank<Kernel>>(result.field.real,
                                                                       op.field.real);
                spatial_derivative_detail::pack_derivative<
                    result_type,
                    MaxDerivativeOrder,
                    D,
                    spatial_derivative_detail::symmetric_rank<Kernel>>(result.field.imaginary,
                                                                       op.field.imaginary);
            };
            (pack.template operator()<Order>(), ...);
        }(orders{});
        return result;
    }

    /** @brief Build the Fourier operator for all requested derivatives.
     * @param wavevector Cartesian wavevector in the base kernel's convention.
     * @param output Destination for real and imaginary operator parts, including the powers of i*k
     *         needed for each derivative. No source has been applied yet.
     */
    LIBEWALD_HOST_DEVICE void reciprocal_space(
        const coordinate_type&                                            wavevector,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, reciprocal_space_impl(wavevector));
    }

    /** @brief Collect the base and derivative kernels' self operators.
     * @param output Destination for one self operator per order, to be applied using contract().
     *         Their signs and conventions are inherited from those kernels.
     */
    LIBEWALD_HOST_DEVICE void self(
        libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, self_impl(orders{}));
    }

    /** @brief Boundary response for every spatial derivative in the bundle.
     *
     * Each derivative kernel evaluates its complete boundary result at the same
     * target position. The results are packed with the same offsets as ordinary
     * field derivatives; no additional source contraction is applied.
     * @param context Global source and boundary data required by the base kernel.
     * @param position Cartesian target position.
     * @param output Destination for the complete packed boundary response.
     */
    LIBEWALD_HOST_DEVICE void zero_mode(
        const zero_mode_context_type&                  context,
        const coordinate_type&                         position,
        libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, zero_mode_impl(context, orders{}, position));
        return;
    }

    /** @brief Apply a bundle operator to one source and pack the field values.
     * @param op Operator pack from real_space() or self(), or one real-valued
     *        component of the split complex reciprocal operator. The evaluator
     *        handles the real and imaginary Fourier components separately.
     * @param source Source tensor or compatible tensor view in the base kernel's
     *        representation, with the same component meaning and shape.
     * @return Field and derivatives in result_layout, without a target-moment
     *         contraction or a sum over other sources.
     */
    template <class Operator, detail::TensorArgument Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type contract(const Operator& op,
                                                            const Source&   source) const noexcept
    {
        result_type result{};
        if constexpr (std::same_as<std::remove_cvref_t<Operator>, reciprocal_component_type>)
            return contract_component(op, source);
        else
        {
            contract_pack(result, op, source, orders{});
            return result;
        }
    }
};

}  // namespace libewald
