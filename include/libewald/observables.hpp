#pragma once

/**
 * @file observables.hpp
 * @brief Generic post-processing of Ewald fields into observables.
 */

#include <concepts>
#include <cstddef>
#include <libewald/execution.hpp>
#include <libewald/tensor.hpp>
#include <libewald/tensor_contraction.hpp>
#include <libewald/tensor_field.hpp>
#include <stdexcept>
#include <type_traits>

namespace libewald
{
/**
 * @brief Caller-owned output fields for per-particle observables.
 *
 * The contraction object supplied to ``evaluate_observables_into`` determines
 * the meaning of each output. The core evaluator does not assume a particular
 * source representation.
 */
template <detail::TensorArgument SourceGradient>
struct ObservableOutputViews
{
    /// @brief Value type returned by the source-gradient contraction.
    using source_gradient_type = std::remove_cvref_t<SourceGradient>;

    /// @brief Per-particle energy contributions.
    TensorFieldView<double> energies;
    /// @brief Per-particle translational forces.
    TensorFieldView<double, 3> forces;
    /// @brief Per-particle derivatives with respect to source components.
    detail::field_view_for_tensor_t<source_gradient_type> source_gradients;

    /// @brief Return the number of particle records represented by the views.
    [[nodiscard]] std::size_t size() const noexcept { return energies.size(); }
};

/**
 * @brief Operations required to convert one local field into observables.
 *
 * The Ewald kernel produces fields and spatial field derivatives. A separate
 * contraction object defines how a source representation couples to them. This
 * also permits generalized source gradients whose shape is not a three-vector.
 */
template <class Contractions, class Source, class Field, class FieldGradient, class SourceGradient>
concept ObservableContractions = requires(const Contractions&  contractions,
                                          const Source&        source,
                                          const Field&         field,
                                          const FieldGradient& field_gradient,
                                          double               scale) {
    { contractions.energy(source, field, scale) } -> std::same_as<double>;
    { contractions.force(source, field_gradient, scale) } -> std::same_as<Tensor<double, 3>>;
    { contractions.source_gradient(source, field, scale) } -> std::same_as<SourceGradient>;
};

/**
 * @brief Evaluate energy, translational force, and source gradients in place.
 *
 * ``fields`` and ``field_gradients`` can come from either direct Ewald or
 * particle-mesh summation. The routine performs no allocation and knows
 * nothing about the analytical kernel that produced them.
 */
template <class Contractions,
          detail::TensorFieldArgument SourceField,
          detail::TensorFieldArgument FieldField,
          detail::TensorFieldArgument GradientField,
          detail::TensorArgument      SourceGradient,
          ExecutionPolicy             Executor>
void evaluate_observables_into(const Contractions&                   contractions,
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
            const auto source = sources[particle];
            const auto field  = fields[particle];
            const auto energy = contractions.energy(source, field, scale);
            const auto force  = contractions.force(source, field_gradients[particle], scale);
            const auto source_gradient = contractions.source_gradient(source, field, scale);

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
