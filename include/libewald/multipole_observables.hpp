#pragma once

/**
 * @file multipole_observables.hpp
 * @brief Observable contractions for Cartesian multipole sources.
 */

#include <cstddef>
#include <libewald/kernels/multipole.hpp>
#include <libewald/observables.hpp>
#include <libewald/tensor_contraction.hpp>
#include <type_traits>
#include <utility>

namespace libewald
{
namespace detail
{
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
[[nodiscard]] double multipole_energy(const Moment& moment,
                                      const Field&  field,
                                      double        scale = 1.0) noexcept
{
    const auto moment_offsets = detail::logical_offsets<0, Moment::rank>(moment);
    const auto field_offsets  = detail::logical_offsets<0, Field::rank>(field);
    double     contraction    = 0.0;
    for (std::size_t component = 0; component < Moment::size; ++component)
    {
        contraction +=
            moment.data()[moment_offsets[component]] * field.data()[field_offsets[component]];
    }
    constexpr double energy_sign = Moment::rank == 0 ? 1.0 : -1.0;
    return energy_sign * scale * contraction;
}

/** @brief Contract a Cartesian multipole with a field derivative to obtain force. */
template <detail::TensorArgument Moment, detail::TensorArgument FieldGradient>
    requires(Moment::rank + 1 == FieldGradient::rank &&
             detail::is_cartesian_tensor<std::remove_cvref_t<Moment>>() &&
             detail::is_cartesian_tensor<std::remove_cvref_t<FieldGradient>>() &&
             std::floating_point<typename std::remove_cvref_t<Moment>::value_type> &&
             std::floating_point<typename std::remove_cvref_t<FieldGradient>::value_type>)
[[nodiscard]] Tensor<double, 3> multipole_force(const Moment&        moment,
                                                const FieldGradient& field_gradient,
                                                double               scale = 1.0) noexcept
{
    constexpr std::size_t rank           = Moment::rank;
    const auto            moment_offsets = detail::logical_offsets<0, rank>(moment);
    const auto            field_offsets  = detail::logical_offsets<0, rank>(field_gradient);
    Tensor<double, 3>     result;
    for (std::size_t component = 0; component < Moment::size; ++component)
    {
        const double moment_value = moment.data()[moment_offsets[component]];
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
[[nodiscard]] auto multipole_source_gradient(const Moment& moment,
                                             const Field&  field,
                                             double        scale = 1.0) noexcept
    -> detail::value_tensor_t<std::remove_cvref_t<Field>>
{
    static_cast<void>(moment);
    using field_type               = std::remove_cvref_t<Field>;
    using result_type              = detail::value_tensor_t<field_type>;
    const auto       field_offsets = detail::logical_offsets<0, Field::rank>(field);
    result_type      result;
    constexpr double energy_sign = Moment::rank == 0 ? 1.0 : -1.0;
    for (std::size_t component = 0; component < result_type::size; ++component)
    {
        result.data()[component] = energy_sign * scale * field.data()[field_offsets[component]];
    }
    return result;
}

/// @brief Energy of a point charge in a scalar electrostatic potential.
[[nodiscard]] inline double charge_energy(double charge, double potential) noexcept
{
    return charge * potential;
}

/// @brief Force on a point charge in an electric field.
template <detail::TensorArgument Field>
    requires(Field::rank == 1 && detail::is_cartesian_tensor<std::remove_cvref_t<Field>>() &&
             std::floating_point<typename std::remove_cvref_t<Field>::value_type>)
[[nodiscard]] Tensor<double, 3> charge_force(double charge, const Field& field) noexcept
{
    Tensor<double, 3> result;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        result(axis) = charge * field(axis);
    }
    return result;
}

/// @brief Energy of a point dipole in an electric field.
template <detail::TensorArgument Moment, detail::TensorArgument Field>
    requires(Moment::rank == 1 && Field::rank == 1)
[[nodiscard]] double dipole_energy(const Moment& moment, const Field& field) noexcept
{
    return multipole_energy(moment, field);
}

/// @brief Translational force on a point dipole.
template <detail::TensorArgument Moment, detail::TensorArgument FieldGradient>
    requires(Moment::rank == 1 && FieldGradient::rank == 2)
[[nodiscard]] Tensor<double, 3> dipole_force(const Moment&        moment,
                                             const FieldGradient& field_gradient) noexcept
{
    return multipole_force(moment, field_gradient);
}

/**
 * @brief Contraction model for Cartesian multipole sources.
 *
 * This adapter is separate from ``observables.hpp``. The Ewald summation and
 * observable evaluator therefore do not special-case multipoles.
 */
struct MultipoleObservableContractions
{
    /// @brief Contract one multipole with its local field.
    template <class Moment, class Field>
    [[nodiscard]] double energy(const Moment& moment,
                                const Field&  field,
                                double        scale = 1.0) const noexcept
    {
        return multipole_energy(moment, field, scale);
    }

    /// @brief Contract one multipole with a spatial field derivative.
    template <class Moment, class FieldGradient>
    [[nodiscard]] Tensor<double, 3> force(const Moment&        moment,
                                          const FieldGradient& field_gradient,
                                          double               scale = 1.0) const noexcept
    {
        return multipole_force(moment, field_gradient, scale);
    }

    /// @brief Return the derivative with respect to source components.
    template <class Moment, class Field>
    [[nodiscard]] auto source_gradient(const Moment& moment,
                                       const Field&  field,
                                       double        scale = 1.0) const noexcept
        -> detail::value_tensor_t<std::remove_cvref_t<Field>>
    {
        return multipole_source_gradient(moment, field, scale);
    }
};

}  // namespace libewald
