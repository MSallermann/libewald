#pragma once

/**
 * @file observables.hpp
 * @brief Energy, force, and torque contractions for local multipole fields.
 */

#include <array>
#include <concepts>
#include <cstddef>
#include <libewald/kernels/multipole.hpp>
#include <libewald/tensor_contraction.hpp>
#include <type_traits>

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

template <std::size_t Rank>
[[nodiscard]] constexpr std::size_t cartesian_linear_index(
    const std::array<std::size_t, Rank>& indices) noexcept
{
    std::size_t result = 0;
    for (const std::size_t index : indices)
    {
        result = 3 * result + index;
    }
    return result;
}

[[nodiscard]] constexpr double levi_civita(std::size_t first,
                                           std::size_t second,
                                           std::size_t third) noexcept
{
    if (first == second || first == third || second == third)
    {
        return 0.0;
    }
    return (first == 0 && second == 1 && third == 2) || (first == 1 && second == 2 && third == 0) ||
                   (first == 2 && second == 0 && third == 1)
               ? 1.0
               : -1.0;
}
}  // namespace detail

/**
 * @brief Contract a multipole with its conjugate local field.
 * @tparam Moment Tensor rank of the source or target multipole.
 * @tparam Field Tensor rank equal to ``Moment::rank``.
 * @param moment Cartesian multipole tensor.
 * @param field Local field tensor conjugate to the multipole.
 * @param scale Optional convention or normalization factor.
 * @return ``scale * q * phi`` for rank-zero charges and
 * ``-scale * contract(moment, field)`` for higher-rank moments.
 *
 * Rank-zero fields are scalar potentials and use ``U = q * phi``. For
 * higher-rank fields the minus sign follows the electrostatic convention
 * ``U = -p . E`` for a dipole. Higher-rank moments may require a
 * convention-dependent factorial or physical prefactor; pass it through
 * ``scale`` rather than hiding it in the tensor contraction.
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

/**
 * @brief Contract a multipole with a field derivative to obtain force.
 * @tparam Moment Rank-``L`` Cartesian multipole tensor.
 * @tparam FieldGradient Rank-``L + 1`` field derivative tensor.
 * @param moment Target multipole tensor.
 * @param field_gradient Field derivative whose last axis is the force axis.
 * @param scale Optional convention or normalization factor.
 * @return Translational force vector.
 *
 * The first ``L`` field axes contract with the multipole and the final axis
 * is retained as the spatial force component. For a dipole this is
 * ``F_j = p_i * d_j E_i``.
 */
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

/**
 * @brief Compute the torque generated by a conjugate field tensor.
 * @tparam Moment Rank-``L`` Cartesian multipole tensor.
 * @tparam Field Rank-``L`` field tensor.
 * @param moment Rotating multipole tensor.
 * @param field Field tensor conjugate to the moment.
 * @param scale Optional convention or normalization factor.
 * @return Torque for an infinitesimal active rotation of the moment.
 *
 * The implementation applies the rotation generator to each tensor axis. For
 * a dipole it reduces to ``moment cross field``. A rank-zero charge has zero
 * torque.
 */
template <detail::TensorArgument Moment, detail::TensorArgument Field>
    requires(
        detail::same_cartesian_shape<std::remove_cvref_t<Moment>, std::remove_cvref_t<Field>>() &&
        std::floating_point<typename std::remove_cvref_t<Moment>::value_type> &&
        std::floating_point<typename std::remove_cvref_t<Field>::value_type>)
[[nodiscard]] Tensor<double, 3> multipole_torque(const Moment& moment,
                                                 const Field&  field,
                                                 double        scale = 1.0) noexcept
{
    constexpr std::size_t rank = Moment::rank;
    Tensor<double, 3>     result;
    if constexpr (rank == 0)
    {
        static_cast<void>(moment);
        static_cast<void>(field);
        static_cast<void>(scale);
        return result;
    }

    const auto moment_offsets = detail::logical_offsets<0, rank>(moment);
    const auto field_offsets  = detail::logical_offsets<0, rank>(field);
    for (std::size_t field_component = 0; field_component < Field::size; ++field_component)
    {
        const auto   indices     = detail::cartesian_indices<rank>(field_component);
        const double field_value = field.data()[field_offsets[field_component]];
        for (std::size_t rotation_axis = 0; rotation_axis < 3; ++rotation_axis)
        {
            for (std::size_t slot = 0; slot < rank; ++slot)
            {
                for (std::size_t replacement = 0; replacement < 3; ++replacement)
                {
                    auto rotated_indices        = indices;
                    rotated_indices[slot]       = replacement;
                    const auto moment_component = detail::cartesian_linear_index(rotated_indices);
                    result(rotation_axis) +=
                        detail::levi_civita(rotation_axis, replacement, indices[slot]) *
                        moment.data()[moment_offsets[moment_component]] * field_value;
                }
            }
        }
    }
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        result(axis) *= scale;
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

/// @brief Torque on a point dipole.
template <detail::TensorArgument Moment, detail::TensorArgument Field>
    requires(Moment::rank == 1 && Field::rank == 1)
[[nodiscard]] Tensor<double, 3> dipole_torque(const Moment& moment, const Field& field) noexcept
{
    return multipole_torque(moment, field);
}

namespace detail
{
template <class Kernel, class Moment, class Field>
concept HasKernelEnergy =
    requires(const Kernel& kernel, const Moment& moment, const Field& field, double scale) {
        { kernel.energy(moment, field, scale) } -> std::same_as<double>;
    };

template <class Kernel, class Moment, class Field>
concept HasKernelForce = requires(
    const Kernel& kernel, const Moment& moment, const Field& field_gradient, double scale) {
    { kernel.force(moment, field_gradient, scale) } -> std::same_as<Tensor<double, 3>>;
};

template <class Kernel, class Moment, class Field>
concept HasKernelTorque =
    requires(const Kernel& kernel, const Moment& moment, const Field& field, double scale) {
        { kernel.torque(moment, field, scale) } -> std::same_as<Tensor<double, 3>>;
    };
}  // namespace detail

/**
 * @brief Apply a kernel-specific energy contraction when one is provided.
 *
 * Kernels may define ``energy(moment, field, scale)`` for source
 * representations whose interaction is not the default Cartesian multipole
 * contraction. Otherwise this function delegates to ``multipole_energy``.
 */
template <class Kernel, detail::TensorArgument Moment, detail::TensorArgument Field>
[[nodiscard]] double kernel_energy(const Kernel& kernel,
                                   const Moment& moment,
                                   const Field&  field,
                                   double        scale = 1.0)
{
    if constexpr (detail::HasKernelEnergy<Kernel, Moment, Field>)
    {
        return kernel.energy(moment, field, scale);
    }
    else
    {
        static_cast<void>(kernel);
        return multipole_energy(moment, field, scale);
    }
}

/**
 * @brief Apply a kernel-specific translational-force contraction when provided.
 *
 * Kernels may define ``force(moment, field_gradient, scale)``. The default is
 * ``multipole_force`` for Cartesian moments.
 */
template <class Kernel, detail::TensorArgument Moment, detail::TensorArgument FieldGradient>
[[nodiscard]] Tensor<double, 3> kernel_force(const Kernel&        kernel,
                                             const Moment&        moment,
                                             const FieldGradient& field_gradient,
                                             double               scale = 1.0)
{
    if constexpr (detail::HasKernelForce<Kernel, Moment, FieldGradient>)
    {
        return kernel.force(moment, field_gradient, scale);
    }
    else
    {
        static_cast<void>(kernel);
        return multipole_force(moment, field_gradient, scale);
    }
}

/**
 * @brief Apply a kernel-specific torque contraction when provided.
 *
 * Kernels may define ``torque(moment, field, scale)``. The default is
 * ``multipole_torque`` for Cartesian moments.
 */
template <class Kernel, detail::TensorArgument Moment, detail::TensorArgument Field>
[[nodiscard]] Tensor<double, 3> kernel_torque(const Kernel& kernel,
                                              const Moment& moment,
                                              const Field&  field,
                                              double        scale = 1.0)
{
    if constexpr (detail::HasKernelTorque<Kernel, Moment, Field>)
    {
        return kernel.torque(moment, field, scale);
    }
    else
    {
        static_cast<void>(kernel);
        return multipole_torque(moment, field, scale);
    }
}

}  // namespace libewald
