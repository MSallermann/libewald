#pragma once

/**
 * @file reciprocal_space_sum.hpp
 * @brief Direct evaluation of the nonzero reciprocal-space Ewald sum.
 */

#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/kernel.hpp>
#include <libewald/lattice_vectors.hpp>
#include <libewald/periodic_cell.hpp>
#include <libewald/tensor_contraction.hpp>
#include <libewald/tensor_field.hpp>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace libewald
{
namespace detail
{
template <class Operator, class Source, class Result>
concept RealReciprocalOperator =
    TensorArgument<Operator> && requires(const Operator& tensor_operator, const Source& source) {
        { contract(tensor_operator, source) } -> std::same_as<Result>;
    };

template <class Operator, class Source, class Result>
concept SplitComplexReciprocalOperator =
    SplitComplexOperatorType<Operator> &&
    TensorArgument<split_complex_operator_component_t<Operator>> &&
    requires(const split_complex_operator_component_t<Operator>& tensor_operator,
             const Source&                                       source) {
        { contract(tensor_operator, source) } -> std::same_as<Result>;
    };

/// @brief Kernel with a reciprocal operator applicable by tensor contraction.
template <class Kernel>
concept ReciprocalSpaceSummationKernel =
    EwaldKernel<Kernel> &&
    std::same_as<typename Kernel::coordinate_type, PeriodicCell::vector_type> &&
    TensorArgument<typename Kernel::source_type> && TensorArgument<typename Kernel::result_type> &&
    std::floating_point<typename Kernel::source_type::value_type> &&
    std::floating_point<typename Kernel::result_type::value_type> &&
    std::default_initializable<typename Kernel::source_type> &&
    (RealReciprocalOperator<typename Kernel::reciprocal_space_operator_type,
                            typename Kernel::source_type,
                            typename Kernel::result_type> ||
     SplitComplexReciprocalOperator<typename Kernel::reciprocal_space_operator_type,
                                    typename Kernel::source_type,
                                    typename Kernel::result_type>);

/** @brief Apply a purely real reciprocal operator to a complex structure factor. */
template <TensorArgument Operator, TensorArgument Source>
[[nodiscard]] auto apply_reciprocal_operator(const Operator& tensor_operator,
                                             const Source&   structure_real,
                                             const Source&   structure_imaginary)
{
    using result_type = decltype(contract(tensor_operator, structure_real));
    return SplitComplexOperator<result_type>{
        .real      = contract(tensor_operator, structure_real),
        .imaginary = contract(tensor_operator, structure_imaginary),
    };
}

/** @brief Apply a split-complex reciprocal operator to a complex structure factor. */
template <SplitComplexOperatorType Operator, TensorArgument Source>
[[nodiscard]] auto apply_reciprocal_operator(const Operator& tensor_operator,
                                             const Source&   structure_real,
                                             const Source&   structure_imaginary)
{
    using operator_type  = std::remove_cvref_t<Operator>;
    using component_type = split_complex_operator_component_t<Operator>;
    using result_type = std::remove_cvref_t<decltype(contract(std::declval<const component_type&>(),
                                                              std::declval<const Source&>()))>;
    SplitComplexOperator<result_type> result;

    if constexpr (operator_type::has_real_part)
    {
        result.real      = contract(tensor_operator.real, structure_real);
        result.imaginary = contract(tensor_operator.real, structure_imaginary);
    }
    if constexpr (operator_type::has_imaginary_part)
    {
        const auto imaginary_imaginary = contract(tensor_operator.imaginary, structure_imaginary);
        const auto imaginary_real      = contract(tensor_operator.imaginary, structure_real);
        for (std::size_t component = 0; component < result_type::size; ++component)
        {
            result.real.data()[component] -= imaginary_imaginary.data()[component];
            result.imaginary.data()[component] += imaginary_real.data()[component];
        }
    }
    return result;
}

/// @brief Cartesian dot product used to form reciprocal-space phases.
template <TensorArgument Position>
double reciprocal_phase(const PeriodicCell::vector_type& wavevector,
                        const Position&                  position) noexcept
{
    double phase = 0.0;
    for (std::size_t axis = 0; axis < PeriodicCell::vector_type::size; ++axis)
    {
        phase += wavevector(axis) * position(axis);
    }
    return phase;
}
}  // namespace detail

/**
 * @brief Evaluate the nonzero reciprocal-space Ewald contribution at every particle.
 * @tparam Kernel Analytical Ewald kernel with a real or split-complex reciprocal operator.
 * @tparam PositionField Owning field or field view matching the kernel coordinate type.
 * @tparam SourceField Owning field or field view matching the kernel source type.
 * @param cell Periodic simulation cell.
 * @param kernel Analytical kernel containing the Ewald splitting parameters.
 * @param positions Tensor field of Cartesian particle positions.
 * @param sources Tensor field of source values carried by the particles.
 * @param cutoff Positive finite spherical reciprocal-space cutoff.
 * @return Owning tensor field containing one accumulated result per particle.
 * @throws std::invalid_argument If the position and source counts differ or the
 * cutoff is not positive and finite.
 * @throws std::overflow_error If the reciprocal-vector search bounds cannot be
 * represented internally.
 *
 * For each nonzero reciprocal lattice vector, the function stores the real and
 * imaginary parts of the structure factor in separate real tensors:
 *
 * @f[
 *   S(\mathbf k) = \sum_j s_j e^{-i\mathbf k\cdot\mathbf r_j}
 *     = S_\mathrm{real}(\mathbf k) + i S_\mathrm{imag}(\mathbf k),
 * @f]
 *
 * where
 *
 * @f[
 *   S_\mathrm{real}(\mathbf k) =
 *     \sum_j s_j\cos(\mathbf k\cdot\mathbf r_j),\qquad
 *   S_\mathrm{imag}(\mathbf k) =
 *     -\sum_j s_j\sin(\mathbf k\cdot\mathbf r_j).
 * @f]
 *
 * Write the reciprocal operator as
 *
 * @f[
 *   \widetilde T_\mathrm{lr}(\mathbf k) = A(\mathbf k) + iB(\mathbf k).
 * @f]
 *
 * Applying it to the structure factor gives real and imaginary mode values
 *
 * @f[
 *   M_\mathrm{real} = A:S_\mathrm{real} - B:S_\mathrm{imag},\qquad
 *   M_\mathrm{imag} = A:S_\mathrm{imag} + B:S_\mathrm{real}.
 * @f]
 *
 * The returned field is the real part of the conventional complex expression
 *
 * @f[
 *   y_i^{\mathrm{reciprocal}}
 *   = \frac{1}{V}\operatorname{Re}\!\left[
 *       \sum_{\mathbf k\ne 0} e^{i\mathbf k\cdot\mathbf r_i}
 *       \widetilde T_\mathrm{lr}(\mathbf k) : S(\mathbf k)
 *     \right]
 *   = \frac{1}{V}\sum_{\mathbf k\ne 0}
 *       \left[M_\mathrm{real}(\mathbf k)\cos(\mathbf k\cdot\mathbf r_i)
 *       - M_\mathrm{imag}(\mathbf k)\sin(\mathbf k\cdot\mathbf r_i)\right].
 * @f]
 *
 * The split real representation avoids complex storage in the summation loop.
 * The reciprocal-vector generator supplies both members of every ``+k`` and
 * ``-k`` pair. The zero mode and self correction are separate contributions
 * and are not applied here. A finite zero mode still belongs in the complete
 * Ewald sum and is evaluated through ``zero_mode``.
 */
template <detail::ReciprocalSpaceSummationKernel Kernel,
          detail::TensorFieldArgument            PositionField,
          detail::TensorFieldArgument            SourceField>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto reciprocal_space_sum(const PeriodicCell&  cell,
                                        const Kernel&        kernel,
                                        const PositionField& positions,
                                        const SourceField&   sources,
                                        double               cutoff)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
{
    detail::validate_cutoff(cutoff);
    if (positions.size() != sources.size())
    {
        throw std::invalid_argument("Position and source counts must match");
    }

    using source_type = typename Kernel::source_type;
    using result_type = typename Kernel::result_type;
    detail::field_for_tensor_t<result_type> results(positions.size());
    if (positions.empty())
    {
        return results;
    }

    // Field views may be strided, so map logical source components to their
    // storage offsets once and reuse the mapping for every particle.
    const auto          source_offsets = detail::logical_offsets<0, source_type::rank>(sources[0]);
    std::vector<double> cosine_phases(positions.size());
    std::vector<double> sine_phases(positions.size());
    const double        inverse_volume = 1.0 / cell.volume();

    for (const auto& wavevector : reciprocal_space_vectors(cell, cutoff))
    {
        source_type structure_real;
        source_type structure_imag;

        // Cache phases because each value is used once for the structure
        // factor and once again when evaluating its particle's result.
        for (std::size_t particle = 0; particle < positions.size(); ++particle)
        {
            const double phase      = detail::reciprocal_phase(wavevector, positions[particle]);
            cosine_phases[particle] = std::cos(phase);
            sine_phases[particle]   = std::sin(phase);

            const auto source = sources[particle];
            for (std::size_t component = 0; component < source_type::size; ++component)
            {
                const auto source_value = source.data()[source_offsets[component]];
                structure_real.data()[component] += source_value * cosine_phases[particle];
                structure_imag.data()[component] -= source_value * sine_phases[particle];
            }
        }

        const auto tensor_operator = kernel.reciprocal_space(wavevector);
        const auto mode =
            detail::apply_reciprocal_operator(tensor_operator, structure_real, structure_imag);
        for (std::size_t target = 0; target < positions.size(); ++target)
        {
            auto target_result = results[target];
            for (std::size_t component = 0; component < result_type::size; ++component)
            {
                target_result.data()[component] +=
                    inverse_volume * (mode.real.data()[component] * cosine_phases[target] -
                                      mode.imaginary.data()[component] * sine_phases[target]);
            }
        }
    }
    return results;
}

}  // namespace libewald
