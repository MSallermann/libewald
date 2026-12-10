#pragma once

/**
 * @file kernels/multipole_observables.hpp
 * @brief Observable contractions for Cartesian multipole sources.
 */

#include <cstddef>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <type_traits>
#include <utility>

namespace libewald
{
namespace detail
{
template <class Left, class Right>
using contraction_scalar_t =
    std::common_type_t<typename Left::value_type, typename Right::value_type>;

template <class Left, class Right>
consteval bool same_cartesian_shape()
{
    if constexpr (Left::rank != Right::rank)
    {
        return false;
    }
    else
    {
        for (std::size_t axis = 0; axis < Left::rank; ++axis)
        {
            if (Left::extents[axis] != 3 || Right::extents[axis] != 3 ||
                Left::extents[axis] != Right::extents[axis])
            {
                return false;
            }
        }
        return true;
    }
}

template <class TensorType>
consteval bool is_cartesian_tensor()
{
    for (const std::size_t extent : TensorType::extents)
    {
        if (extent != 3)
        {
            return false;
        }
    }
    return true;
}

template <class TensorType, std::size_t... Axes>
auto value_tensor_type(std::index_sequence<Axes...>)
    -> Tensor<typename TensorType::value_type, TensorType::extents[Axes]...>;

template <class TensorType>
using value_tensor_t =
    decltype(value_tensor_type<TensorType>(std::make_index_sequence<TensorType::rank>{}));
}  // namespace detail

/**
 * @brief Contract a Cartesian multipole with its conjugate local field.
 *
 * Rank-zero sources use ``U = q phi``. Higher-rank sources use the
 * electrostatic convention ``U = -M:F``; convention-dependent factors belong
 * in ``scale``.
 */
template <detail::TensorArgument Moment, detail::TensorArgument Field>
    requires(
        detail::same_cartesian_shape<std::remove_cvref_t<Moment>, std::remove_cvref_t<Field>>() &&
        std::floating_point<typename std::remove_cvref_t<Moment>::value_type> &&
        std::floating_point<typename std::remove_cvref_t<Field>::value_type>)
[[nodiscard]] detail::contraction_scalar_t<Moment, Field> multipole_energy(
    const Moment&                               moment,
    const Field&                                field,
    detail::contraction_scalar_t<Moment, Field> scale = 1) noexcept
{
    const auto moment_offsets = detail::logical_offsets<0, Moment::rank>(moment);
    const auto field_offsets  = detail::logical_offsets<0, Field::rank>(field);
    detail::contraction_scalar_t<Moment, Field> contraction = 0.0;
    for (std::size_t component = 0; component < Moment::size; ++component)
    {
        contraction +=
            moment.data()[moment_offsets[component]] * field.data()[field_offsets[component]];
    }
    constexpr detail::contraction_scalar_t<Moment, Field> energy_sign = Moment::rank == 0 ? 1 : -1;
    return energy_sign * scale * contraction;
}

/** @brief Contract a Cartesian multipole with a field derivative to obtain force. */
template <detail::TensorArgument Moment, detail::TensorArgument FieldGradient>
    requires(Moment::rank + 1 == FieldGradient::rank &&
             detail::is_cartesian_tensor<std::remove_cvref_t<Moment>>() &&
             detail::is_cartesian_tensor<std::remove_cvref_t<FieldGradient>>() &&
             std::floating_point<typename std::remove_cvref_t<Moment>::value_type> &&
             std::floating_point<typename std::remove_cvref_t<FieldGradient>::value_type>)
[[nodiscard]] Tensor<detail::contraction_scalar_t<Moment, FieldGradient>, 3> multipole_force(
    const Moment&                                       moment,
    const FieldGradient&                                field_gradient,
    detail::contraction_scalar_t<Moment, FieldGradient> scale = 1) noexcept
{
    constexpr std::size_t rank           = Moment::rank;
    const auto            moment_offsets = detail::logical_offsets<0, rank>(moment);
    const auto            field_offsets  = detail::logical_offsets<0, rank>(field_gradient);
    Tensor<detail::contraction_scalar_t<Moment, FieldGradient>, 3> result;
    for (std::size_t component = 0; component < Moment::size; ++component)
    {
        const detail::contraction_scalar_t<Moment, FieldGradient> moment_value =
            moment.data()[moment_offsets[component]];
        for (std::size_t force_axis = 0; force_axis < 3; ++force_axis)
        {
            result(force_axis) +=
                moment_value *
                field_gradient
                    .data()[field_offsets[component] + static_cast<std::ptrdiff_t>(force_axis) *
                                                           field_gradient.strides()[rank]];
        }
    }
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        result(axis) *= scale;
    }
    return result;
}

/** @brief Derivative of multipole energy with respect to source components. */
template <detail::TensorArgument Moment, detail::TensorArgument Field>
    requires(
        detail::same_cartesian_shape<std::remove_cvref_t<Moment>, std::remove_cvref_t<Field>>() &&
        std::floating_point<typename std::remove_cvref_t<Moment>::value_type> &&
        std::floating_point<typename std::remove_cvref_t<Field>::value_type>)
[[nodiscard]] auto multipole_source_gradient(const Moment&              moment,
                                             const Field&               field,
                                             typename Field::value_type scale = 1) noexcept
    -> detail::value_tensor_t<std::remove_cvref_t<Field>>
{
    static_cast<void>(moment);
    using field_type          = std::remove_cvref_t<Field>;
    using result_type         = detail::value_tensor_t<field_type>;
    const auto  field_offsets = detail::logical_offsets<0, Field::rank>(field);
    result_type result;
    constexpr typename Field::value_type energy_sign = Moment::rank == 0 ? 1 : -1;
    for (std::size_t component = 0; component < result_type::size; ++component)
    {
        result.data()[component] = energy_sign * scale * field.data()[field_offsets[component]];
    }
    return result;
}

/// @brief Energy of a point charge in a scalar electrostatic potential.
template <std::floating_point Real>
[[nodiscard]] inline Real charge_energy(Real charge, Real potential) noexcept
{
    return charge * potential;
}

/// @brief Force on a point charge in an electric field.
template <detail::TensorArgument Field>
    requires(Field::rank == 1 && detail::is_cartesian_tensor<std::remove_cvref_t<Field>>() &&
             std::floating_point<typename std::remove_cvref_t<Field>::value_type>)
[[nodiscard]] Tensor<typename Field::value_type, 3> charge_force(typename Field::value_type charge,
                                                                 const Field& field) noexcept
{
    Tensor<typename Field::value_type, 3> result;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        result(axis) = charge * field(axis);
    }
    return result;
}

}  // namespace libewald
