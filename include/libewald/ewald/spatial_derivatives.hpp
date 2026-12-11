#pragma once

/**
 * @file ewald/spatial_derivatives.hpp
 * @brief Explicit bundles of a field and its symmetric spatial derivatives.
 *
 * A ``SpatialDerivativeBundle`` is an opt-in fast path for a related set of
 * fields.  It represents derivatives by unordered Cartesian multi-indices,
 * so mixed derivatives occur once rather than once for every permutation.  In
 * reciprocal space the bundle multiplies one kernel operator by the required
 * powers of ``i k``; this allows all requested derivatives to share the same
 * structure factor, forward FFT, and inverse FFT.
 *
 * The source type is unchanged.  Therefore source-component derivatives remain
 * available through the same linear map: evaluating the bundle with a source
 * direction ``delta_s`` returns ``(dF/ds) delta_s`` for every packed spatial
 * derivative.  A complete source Jacobian can be assembled from basis
 * directions when it is needed.  For an energy coupling, the application still
 * supplies the coupling derivative with respect to the source components.
 *
 * A kernel participating in a bundle opts in through two compile-time
 * customization points: the nested type
 * ``spatial_derivative_kernel<Order>`` names the kernel type for an additional
 * ``Order`` spatial derivatives, and ``spatial_derivative<Order>()`` constructs
 * a value of that type.  The latter carries the same parameters as the base
 * kernel.  The built-in multipole kernels provide this interface.  The
 * output's final axis contains the channels in this
 * order: order zero, then ``(x)``, ``(y)``, ``(z)``, then ``(xx)``, ``(xy)``,
 * ``(xz)``, ``(yy)``, ``(yz)``, ``(zz)``, and so on.  The preceding axes are
 * the base kernel's result axes.  ``SpatialDerivativeLayout<MaxOrder>``
 * provides the channel count and maps a channel to its unordered Cartesian
 * multi-index.
 */

#include <array>
#include <concepts>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor.hpp>
#include <libewald/detail/kernel_contraction.hpp>
#include <type_traits>
#include <utility>

namespace libewald
{
namespace detail::spatial_derivative
{
/// @brief Small recursive aggregate usable in host and device numerical tasks.
template <class... Values>
struct ValuePack;

template <>
struct ValuePack<>
{
};

template <class Head, class... Tail>
struct ValuePack<Head, Tail...>
{
    Head               head;
    ValuePack<Tail...> tail;
};

template <class... Values>
LIBEWALD_HOST_DEVICE ValuePack<> make_value_pack() noexcept
{
    return {};
}

template <class Head, class... Tail>
LIBEWALD_HOST_DEVICE auto make_value_pack(Head&& head, Tail&&... tail) noexcept
    -> ValuePack<std::remove_cvref_t<Head>, std::remove_cvref_t<Tail>...>
{
    return {std::forward<Head>(head), make_value_pack(std::forward<Tail>(tail)...)};
}

template <std::size_t Index, class Head, class... Tail>
LIBEWALD_HOST_DEVICE decltype(auto) get(ValuePack<Head, Tail...>& values) noexcept
{
    if constexpr (Index == 0)
        return (values.head);
    else
        return get<Index - 1>(values.tail);
}

template <std::size_t Index, class Head, class... Tail>
LIBEWALD_HOST_DEVICE decltype(auto) get(const ValuePack<Head, Tail...>& values) noexcept
{
    if constexpr (Index == 0)
        return (values.head);
    else
        return get<Index - 1>(values.tail);
}

/// Number of unordered Cartesian derivative components of one order.
template <std::size_t Order>
inline constexpr std::size_t component_count = (Order + 1) * (Order + 2) / 2;

/// Number of channels containing all derivatives from zero through MaxOrder.
template <std::size_t MaxOrder>
consteval std::size_t channel_count() noexcept
{
    std::size_t result = 0;
    for (std::size_t order = 0; order <= MaxOrder; ++order) result += (order + 1) * (order + 2) / 2;
    return result;
}

template <std::size_t MaxOrder>
inline constexpr std::size_t total_channel_count = channel_count<MaxOrder>();

template <std::size_t Order>
consteval std::size_t channel_offset() noexcept
{
    std::size_t result = 0;
    for (std::size_t order = 0; order < Order; ++order) result += (order + 1) * (order + 2) / 2;
    return result;
}

/// Counts of x, y, and z in a symmetric Cartesian multi-index.
struct MultiIndex
{
    std::size_t x;
    std::size_t y;
    std::size_t z;
};

/** @brief Return the local lexicographic component for one symmetric order. */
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

/** @brief Decode the flattened bundle channel into its derivative multi-index. */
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

template <std::size_t Order>
LIBEWALD_HOST_DEVICE constexpr std::size_t power_of_three() noexcept
{
    std::size_t result = 1;
    for (std::size_t i = 0; i < Order; ++i) result *= 3;
    return result;
}

/** @brief Linear index of x...xy...y z...z in a rank-Order Cartesian tensor. */
LIBEWALD_HOST_DEVICE constexpr std::size_t ordered_component_index(MultiIndex index) noexcept
{
    std::size_t result = 0;
    for (std::size_t i = 0; i < index.x; ++i) result = result * 3;
    for (std::size_t i = 0; i < index.y; ++i) result = result * 3 + 1;
    for (std::size_t i = 0; i < index.z; ++i) result = result * 3 + 2;
    return result;
}

template <class BaseResult, std::size_t Channels, std::size_t... Axes>
auto append_channel_axis(std::index_sequence<Axes...>)
    -> Tensor<typename BaseResult::value_type, BaseResult::extents[Axes]..., Channels>;

template <class BaseResult, std::size_t Channels>
using appended_result_t = decltype(append_channel_axis<BaseResult, Channels>(
    std::make_index_sequence<BaseResult::rank>{}));

template <class Kernel, std::size_t Order, class = void>
struct derivative_kernel_selector;

template <class Kernel>
struct derivative_kernel_selector<Kernel, 0>
{
    using type = Kernel;
};

template <class Kernel, std::size_t Order>
struct derivative_kernel_selector<
    Kernel,
    Order,
    std::void_t<typename Kernel::template spatial_derivative_kernel<Order>>>
{
    using type = typename Kernel::template spatial_derivative_kernel<Order>;
};

template <class Kernel, std::size_t Order>
using derivative_kernel_t = typename derivative_kernel_selector<Kernel, Order>::type;

template <class Kernel, std::size_t Order>
concept DerivativeProvider = (Order == 0) || requires(const Kernel& kernel) {
    typename Kernel::template spatial_derivative_kernel<Order>;
    {
        kernel.template spatial_derivative<Order>()
    } noexcept -> std::same_as<derivative_kernel_t<Kernel, Order>>;
};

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
               derivative_result_layout<typename Kernel::result_type,
                                        typename Derivative::result_type,
                                        Order>();
    }
}

template <class Kernel, std::size_t... Orders>
consteval bool valid_derivative_sequence(std::index_sequence<Orders...>) noexcept
{
    return (valid_derivative<Kernel, Orders>() && ...);
}

template <class Kernel, std::size_t... Orders>
auto real_operator_pack_type(std::index_sequence<Orders...>)
    -> ValuePack<typename derivative_kernel_t<Kernel, Orders>::real_space_operator_type...>;

template <class Kernel, std::size_t... Orders>
auto self_operator_pack_type(std::index_sequence<Orders...>)
    -> ValuePack<typename derivative_kernel_t<Kernel, Orders>::self_operator_type...>;

template <class Result, std::size_t MaxOrder, std::size_t Order>
LIBEWALD_HOST_DEVICE void pack_derivative(Result& packed, const auto& value) noexcept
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
            packed.data()[component * channels + offset + local] = value.data()[source_component];
        }
    }
}

template <class BaseComponent, class Real, std::size_t Channels>
struct ReciprocalComponent
{
    BaseComponent              operator_value{};
    std::array<Real, Channels> factors{};
};

template <class Base,
          bool Split = SplitComplexOperatorType<typename Base::reciprocal_space_operator_type>>
struct base_reciprocal_component
{
    using type = typename Base::reciprocal_space_operator_type;
};

template <class Base>
struct base_reciprocal_component<Base, true>
{
    using type = split_complex_operator_component_t<typename Base::reciprocal_space_operator_type>;
};

template <class Base>
using base_reciprocal_component_t = typename base_reciprocal_component<Base>::type;

template <class Base>
inline constexpr bool base_has_real_part = []
{
    if constexpr (SplitComplexOperatorType<typename Base::reciprocal_space_operator_type>)
        return Base::reciprocal_space_operator_type::has_real_part;
    else
        return true;
}();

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

/** @brief Unordered Cartesian multi-index identifying one spatial derivative.
 *
 * For example, ``{2, 1, 0}`` identifies the symmetric ``xxy`` derivative.
 * The components count occurrences of each Cartesian axis, so permutations of
 * the same derivative have one shared representation.
 */
struct SpatialDerivativeIndex
{
    std::size_t x;
    std::size_t y;
    std::size_t z;

    LIBEWALD_HOST_DEVICE constexpr bool operator==(const SpatialDerivativeIndex&) const noexcept =
        default;
};

/** @brief Public layout of the flattened channels in a spatial derivative bundle.
 *
 * Channels are grouped by derivative order.  Order zero occupies the first
 * channel, followed by the first-order channels ``x``, ``y``, ``z``, then the
 * second-order channels ``xx``, ``xy``, ``xz``, ``yy``, ``yz``, ``zz``, and so
 * on.  The channel count includes every order from zero through ``MaxOrder``.
 * ``channel_for`` maps a symmetric multi-index back to its channel, so callers
 * do not need to depend on the flattening order.  ``channel_for`` and
 * ``channel_order`` return ``invalid_channel`` for invalid arguments;
 * ``channel_index`` requires a valid channel.
 */
template <std::size_t MaxOrder>
struct SpatialDerivativeLayout
{
    static constexpr std::size_t channel_count =
        detail::spatial_derivative::total_channel_count<MaxOrder>;
    static constexpr std::size_t invalid_channel = channel_count;

    /** @brief Return the unordered Cartesian multi-index for one channel. */
    [[nodiscard]] LIBEWALD_HOST_DEVICE static constexpr SpatialDerivativeIndex channel_index(
        std::size_t channel) noexcept
    {
        const auto index = detail::spatial_derivative::channel_index<MaxOrder>(channel);
        return {index.x, index.y, index.z};
    }

    /** @brief Return the derivative order represented by one channel. */
    [[nodiscard]] LIBEWALD_HOST_DEVICE static constexpr std::size_t channel_order(
        std::size_t channel) noexcept
    {
        if (channel >= channel_count) return invalid_channel;
        return detail::spatial_derivative::channel_order<MaxOrder>(channel);
    }

    /**
     * @brief Return the flattened channel for an unordered Cartesian index.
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

/** @brief Whether a kernel supplies compatible analytic spatial derivatives.
 *
 * A participating kernel provides a ``spatial_derivative_kernel<Order>`` type
 * and a ``spatial_derivative<Order>()`` factory for every order through
 * ``MaxOrder``.  The resulting kernels must satisfy ``EwaldKernel`` and retain
 * compatible coordinate, source, context, and result layouts.
 */
template <class Kernel, std::size_t MaxOrder>
concept SpatialDerivativeProvider =
    EwaldKernel<Kernel> && detail::spatial_derivative::valid_derivative_sequence<Kernel>(
                               std::make_index_sequence<MaxOrder + 1>{});

/**
 * @brief Pack a field and symmetric spatial derivatives into one kernel.
 *
 * @tparam Kernel Base kernel producing the order-zero field.
 * @tparam MaxDerivativeOrder Highest spatial derivative order to include.
 *
 * The bundle is itself an ordinary Ewald kernel and can therefore be passed
 * to ``FieldKernel`` and ``PreparedPlan``.  Its result shape is the base result
 * shape with one final axis of
 * ``sum(d + 1 choose 2, d = 0..MaxDerivativeOrder)`` channels.  In reciprocal
 * space one base operator is reused: each channel is generated by multiplying
 * it by the corresponding symmetric product of ``i*k``.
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
    static constexpr std::size_t channel_count =
        SpatialDerivativeLayout<MaxDerivativeOrder>::channel_count;
    using result_type =
        spatial_derivative_detail::appended_result_t<base_result_type, channel_count>;
    using base_component_type = spatial_derivative_detail::base_reciprocal_component_t<Kernel>;
    using reciprocal_component_type = spatial_derivative_detail::
        ReciprocalComponent<base_component_type, scalar_type, channel_count>;
    using reciprocal_space_operator_type =
        SplitComplexOperator<reciprocal_component_type, true, true>;
    using zero_mode_context_type = typename Kernel::zero_mode_context_type;

   private:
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

    template <std::size_t... Order>
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto real_space_impl(
        const coordinate_type& displacement, std::index_sequence<Order...>) const noexcept
        -> real_space_operator_pack_type
    {
        return spatial_derivative_detail::make_value_pack(
            derivative_kernel<Order>().real_space(displacement)...);
    }

    template <std::size_t... Order>
    [[nodiscard]] auto self_impl(std::index_sequence<Order...>) const noexcept
        -> self_operator_pack_type
    {
        return spatial_derivative_detail::make_value_pack(derivative_kernel<Order>().self()...);
    }

    template <std::size_t Order, class OperatorPack, class Source>
    LIBEWALD_HOST_DEVICE void contract_one(result_type&        result,
                                           const OperatorPack& operators,
                                           const Source&       source) const noexcept
    {
        const auto value = detail::contract_with_kernel(
            derivative_kernel<Order>(), spatial_derivative_detail::get<Order>(operators), source);
        spatial_derivative_detail::pack_derivative<result_type, MaxDerivativeOrder, Order>(result,
                                                                                           value);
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
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type zero_mode_impl(
        const zero_mode_context_type& context, std::index_sequence<Order...>) const noexcept
    {
        result_type result;
        (spatial_derivative_detail::pack_derivative<result_type, MaxDerivativeOrder, Order>(
             result, derivative_kernel<Order>().zero_mode(context)),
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
        for (std::size_t component = 0; component < base_result_type::size; ++component)
            for (std::size_t channel = 0; channel < channel_count; ++channel)
                result.data()[component * channel_count + channel] =
                    value.data()[component] * operator_value.factors[channel];
        return result;
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE reciprocal_space_operator_type
    reciprocal_space_impl(const coordinate_type& wavevector) const noexcept
    {
        using BaseOperator       = typename Kernel::reciprocal_space_operator_type;
        const auto          base = kernel_.reciprocal_space(wavevector);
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

    explicit SpatialDerivativeBundle(Kernel kernel) noexcept : kernel_(std::move(kernel)) {}

    [[nodiscard]] const Kernel& kernel() const noexcept { return kernel_; }

    [[nodiscard]] LIBEWALD_HOST_DEVICE real_space_operator_type
    real_space(const coordinate_type& displacement) const noexcept
    {
        return real_space_impl(displacement, orders{});
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE reciprocal_space_operator_type
    reciprocal_space(const coordinate_type& wavevector) const noexcept
    {
        return reciprocal_space_impl(wavevector);
    }

    [[nodiscard]] self_operator_type self() const noexcept { return self_impl(orders{}); }

    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    zero_mode(const zero_mode_context_type& context) const noexcept
    {
        return zero_mode_impl(context, orders{});
    }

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
