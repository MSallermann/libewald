#pragma once
#include <libewald/ewald/summation/reciprocal_space.hpp>

#include "kernel_value.hpp"

namespace test_support
{
using namespace libewald;

// Serial reference for checking prepared CPU/CUDA and mesh evaluations.
// Keep this independent of their reduction tasks; allocations are test-only.
template <libewald::summation::ReciprocalSpaceSummationKernel Kernel,
          libewald::detail::TensorFieldArgument               PositionField,
          libewald::detail::TensorFieldArgument               SourceField>
    requires(
        libewald::detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
        libewald::detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto reciprocal_reference(
    const PeriodicCell<libewald::detail::kernel_scalar_t<Kernel>>& cell,
    const Kernel&                                                  kernel,
    const PositionField&                                           positions,
    const SourceField&                                             sources,
    libewald::detail::kernel_scalar_t<Kernel>                      cutoff)
    -> libewald::detail::field_for_tensor_t<typename Kernel::result_type>
{
    libewald::detail::validate_cutoff(cutoff);
    if (positions.size() != sources.size())
    {
        throw std::invalid_argument("Position and source counts must match");
    }

    using scalar_type = libewald::detail::kernel_scalar_t<Kernel>;
    using source_type = typename Kernel::source_type;
    using result_type = typename Kernel::result_type;
    libewald::detail::field_for_tensor_t<result_type> results(positions.size());
    if (positions.empty())
    {
        return results;
    }

    // Field views may be strided, so map logical source components to their
    // storage offsets once and reuse the mapping for every particle.
    const auto source_offsets = libewald::detail::logical_offsets<0, source_type::rank>(sources[0]);
    std::vector<scalar_type> cosine_phases(positions.size());
    std::vector<scalar_type> sine_phases(positions.size());
    const scalar_type        inverse_volume = scalar_type{1} / cell.volume();

    for (const auto& wavevector : reciprocal_space_vectors(cell, cutoff))
    {
        source_type structure_real;
        source_type structure_imag;

        // Cache phases because each value is used once for the structure
        // factor and once again when evaluating its particle's result.
        for (std::size_t particle = 0; particle < positions.size(); ++particle)
        {
            const scalar_type phase =
                libewald::summation::reciprocal_phase(wavevector, positions[particle]);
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

        const auto mode =
            kernel.prepare_reciprocal_space(wavevector).apply(structure_real, structure_imag);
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
}  // namespace test_support
