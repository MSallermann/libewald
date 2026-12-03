#pragma once

/**
 * @file observables.hpp
 * @brief Energy, force, and source-gradient contractions for local fields.
 */

#include <concepts>
#include <cstddef>
#include <libewald/execution.hpp>
#include <libewald/kernels/multipole.hpp>
#include <libewald/tensor_contraction.hpp>
#include <libewald/tensor_field.hpp>
#include <stdexcept>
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
 * @brief Kernel-provided energy contraction.
 *
 * A kernel may define ``energy(moment, field, scale)`` when its source or
 * field representation needs a convention different from the Cartesian
 * multipole fallback.
 */
template <class Kernel, class Moment, class Field>
concept KernelEnergyContraction =
    requires(const Kernel& kernel, const Moment& moment, const Field& field, double scale) {
        { kernel.energy(moment, field, scale) } -> std::same_as<double>;
    };

/**
 * @brief Kernel-provided translational-force contraction.
 *
 * The field argument contains the spatial derivative needed by the kernel.
 */
template <class Kernel, class Moment, class Field>
concept KernelForceContraction = requires(
    const Kernel& kernel, const Moment& moment, const Field& field_gradient, double scale) {
    { kernel.force(moment, field_gradient, scale) } -> std::same_as<Tensor<double, 3>>;
};

/**
 * @brief Kernel-provided derivative with respect to source components.
 *
 * The returned tensor is the derivative of the observable energy with respect
 * to the generalized source components. It need not be a three-vector.
 */
template <class Kernel, class Moment, class Field, class SourceGradient>
concept KernelSourceGradientContraction =
    requires(const Kernel& kernel, const Moment& moment, const Field& field, double scale) {
        { kernel.source_gradient(moment, field, scale) } -> std::same_as<SourceGradient>;
    };

/**
 * @brief Default derivative of a Cartesian multipole energy with respect to its source.
 */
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

/**
 * @brief Caller-owned output fields for per-particle observables.
 *
 * The fields must have the same number of particles. ``energies`` stores the
 * local contribution for each particle; the caller applies any pair-counting
 * factor such as one half when combining several field evaluations. The force
 * and source-gradient fields are overwritten by the observable evaluation.
 */
template <detail::TensorArgument SourceGradient>
struct ObservableOutputViews
{
    using source_gradient_type = std::remove_cvref_t<SourceGradient>;

    TensorFieldView<double>                               energies;
    TensorFieldView<double, 3>                            forces;
    detail::field_view_for_tensor_t<source_gradient_type> source_gradients;

    /// @brief Return the number of particle records represented by the views.
    [[nodiscard]] std::size_t size() const noexcept { return energies.size(); }
};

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
    if constexpr (KernelEnergyContraction<Kernel, Moment, Field>)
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
    if constexpr (KernelForceContraction<Kernel, Moment, FieldGradient>)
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
 * @brief Apply a kernel-specific source-component derivative when provided.
 *
 * The default is the derivative of the Cartesian multipole energy with
 * respect to the source tensor. Kernels with a different source manifold can
 * provide ``source_gradient(moment, field, scale)`` and return their own
 * generalized-gradient type.
 */
template <class Kernel,
          detail::TensorArgument Moment,
          detail::TensorArgument Field,
          detail::TensorArgument SourceGradient>
[[nodiscard]] SourceGradient kernel_source_gradient(const Kernel& kernel,
                                                    const Moment& moment,
                                                    const Field&  field,
                                                    double        scale = 1.0)
{
    if constexpr (KernelSourceGradientContraction<Kernel, Moment, Field, SourceGradient>)
    {
        return kernel.source_gradient(moment, field, scale);
    }
    else
    {
        static_cast<void>(kernel);
        return multipole_source_gradient(moment, field, scale);
    }
}

/**
 * @brief Complete observable contraction capability for one source record.
 *
 * The concept is satisfied by the built-in Cartesian multipole contractions
 * or by a kernel that supplies compatible ``energy``, ``force``, and
 * ``source_gradient`` members. The field and derivative tensors are supplied by the
 * caller, so a direct sum and a mesh sum can share this interface.
 */
template <class Kernel, class Moment, class Field, class FieldGradient, class SourceGradient>
concept ObservableKernel =
    detail::TensorArgument<Moment> && detail::TensorArgument<Field> &&
    detail::TensorArgument<FieldGradient> && detail::TensorArgument<SourceGradient> &&
    requires(const Kernel&        kernel,
             const Moment&        moment,
             const Field&         field,
             const FieldGradient& field_gradient) {
        { kernel_energy(kernel, moment, field, 1.0) } -> std::same_as<double>;
        { kernel_force(kernel, moment, field_gradient, 1.0) } -> std::same_as<Tensor<double, 3>>;
        { kernel_source_gradient(kernel, moment, field, 1.0) } -> std::same_as<SourceGradient>;
    };

/**
 * @brief Evaluate local energy, force, and source-gradient fields without allocation.
 * @tparam Kernel Kernel providing optional observable contractions.
 * @tparam SourceField Per-particle source tensors.
 * @tparam FieldField Per-particle local fields used for energy and source gradients.
 * @tparam GradientField Per-particle field derivatives used for force.
 * @tparam Executor Indexed loop executor.
 * @param kernel Kernel-specific observable contraction provider.
 * @param sources Source tensors carried by the particles.
 * @param fields Local fields conjugate to the sources.
 * @param field_gradients Spatial field derivatives used for translation forces.
 * @param outputs Caller-owned energy, force, and source-gradient fields.
 * @param executor Executor used for the independent particle evaluations.
 * @param scale Convention or normalization factor passed to each contraction.
 *
 * This routine is deliberately independent of how the local fields were
 * generated. Direct Ewald and particle-mesh implementations can therefore use
 * the same observable stage. The default contractions handle Cartesian
 * multipoles; a kernel can override any operation by providing the matching
 * ``energy``, ``force``, or ``source_gradient`` member.
 */
template <class Kernel,
          detail::TensorFieldArgument SourceField,
          detail::TensorFieldArgument FieldField,
          detail::TensorFieldArgument GradientField,
          detail::TensorArgument      SourceGradient,
          ExecutionPolicy             Executor>
void evaluate_observables_into(const Kernel&                         kernel,
                               const SourceField&                    sources,
                               const FieldField&                     fields,
                               const GradientField&                  field_gradients,
                               ObservableOutputViews<SourceGradient> outputs,
                               const Executor&                       executor,
                               double                                scale = 1.0)
{
    const std::size_t particle_count = sources.size();
    if (fields.size() != particle_count || field_gradients.size() != particle_count ||
        outputs.energies.size() != particle_count || outputs.forces.size() != particle_count ||
        outputs.source_gradients.size() != particle_count)
    {
        throw std::invalid_argument("Observable field counts must match");
    }
    if (particle_count == 0)
    {
        return;
    }

    const auto energy_offsets = detail::logical_offsets<0, 0>(outputs.energies[0]);
    const auto force_offsets  = detail::logical_offsets<0, 1>(outputs.forces[0]);
    const auto source_gradient_offsets =
        detail::logical_offsets<0, SourceGradient::rank>(outputs.source_gradients[0]);

    executor.for_each(
        particle_count,
        [&](std::size_t particle, std::size_t worker)
        {
            static_cast<void>(worker);
            const auto energy = kernel_energy(kernel, sources[particle], fields[particle], scale);
            const auto force =
                kernel_force(kernel, sources[particle], field_gradients[particle], scale);
            const auto source_gradient = kernel_source_gradient<Kernel,
                                                                decltype(sources[particle]),
                                                                decltype(fields[particle]),
                                                                SourceGradient>(
                kernel, sources[particle], fields[particle], scale);

            auto energy_output                      = outputs.energies[particle];
            auto force_output                       = outputs.forces[particle];
            auto source_gradient_output             = outputs.source_gradients[particle];
            energy_output.data()[energy_offsets[0]] = energy;
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                force_output.data()[force_offsets[axis]] = force(axis);
            }
            for (std::size_t component = 0; component < SourceGradient::size; ++component)
            {
                source_gradient_output.data()[source_gradient_offsets[component]] =
                    source_gradient.data()[component];
            }
        });
}

}  // namespace libewald
