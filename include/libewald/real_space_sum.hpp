#pragma once

/**
 * @file real_space_sum.hpp
 * @brief Direct evaluation of the real-space part of an Ewald sum.
 */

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

namespace libewald
{

namespace detail
{
/// @brief Kernel whose real-space operator can be applied by tensor contraction.
template <class Kernel>
concept RealSpaceSummationKernel =
    EwaldKernel<Kernel> &&
    std::same_as<typename Kernel::coordinate_type, PeriodicCell::vector_type> &&
    TensorArgument<typename Kernel::real_space_operator_type> &&
    TensorArgument<typename Kernel::source_type> &&
    requires(const typename Kernel::real_space_operator_type& tensor_operator,
             const typename Kernel::source_type&              source) {
        { contract(tensor_operator, source) } -> std::same_as<typename Kernel::result_type>;
    };

/// @brief Check that a field's component type and shape match a tensor type.
template <TensorFieldArgument Field, TensorArgument TensorType>
consteval bool field_matches_tensor()
{
    using field_type  = std::remove_cvref_t<Field>;
    using tensor_type = std::remove_cvref_t<TensorType>;
    if constexpr (field_type::rank != tensor_type::rank ||
                  !std::same_as<typename field_type::value_type, typename tensor_type::value_type>)
    {
        return false;
    }
    else
    {
        for (std::size_t axis = 0; axis < field_type::rank; ++axis)
        {
            if (field_type::extents[axis] != tensor_type::extents[axis])
            {
                return false;
            }
        }
        return true;
    }
}

/// @brief Form a tensor field from the element type and shape of a tensor.
template <TensorArgument TensorType, std::size_t... Axes>
auto field_for_tensor(std::index_sequence<Axes...>)
    -> TensorField<typename TensorType::value_type, TensorType::extents[Axes]...>;

template <TensorArgument TensorType>
using field_for_tensor_t =
    decltype(field_for_tensor<TensorType>(std::make_index_sequence<TensorType::rank>{}));

/// @brief Return whether a Cartesian vector is exactly the origin.
inline bool is_zero_vector(const PeriodicCell::vector_type& vector) noexcept
{
    return vector(0) == 0.0 && vector(1) == 0.0 && vector(2) == 0.0;
}
}  // namespace detail

/**
 * @brief Evaluate the direct real-space Ewald contribution at every particle.
 * @tparam Kernel Analytical Ewald kernel compatible with tensor contraction.
 * @tparam PositionField Owning field or field view matching the kernel coordinate type.
 * @tparam SourceField Owning field or field view matching the kernel source type.
 * @param cell Periodic simulation cell.
 * @param kernel Analytical kernel containing the Ewald splitting parameters.
 * @param positions Tensor field of Cartesian particle positions.
 * @param sources Tensor field of source values carried by the particles.
 * @param cutoff Positive finite spherical real-space cutoff.
 * @return Owning tensor field containing one accumulated result per particle.
 * @throws std::invalid_argument If the position and source counts differ or the
 * cutoff is not positive and finite.
 * @throws std::overflow_error If the lattice-vector search bounds cannot be
 * represented internally.
 *
 * For target ``i`` and source ``j``, the displacement passed to the kernel is
 * ``positions[i] - positions[j] + A * n``. The function evaluates
 *
 * @f[
 *   y_i^{\mathrm{real}} =
 *   \sum_j \sum_{\mathbf n}'
 *   T_\mathrm{sr}(\mathbf r_i - \mathbf r_j + A\mathbf n) s_j.
 * @f]
 *
 * The prime excludes only the ``i == j`` and ``n == 0`` self interaction.
 * Nonzero periodic images of a particle remain part of the sum. The current
 * implementation is a direct pair loop and does not use a neighbor list.
 */
template <detail::RealSpaceSummationKernel Kernel,
          detail::TensorFieldArgument      PositionField,
          detail::TensorFieldArgument      SourceField>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto real_space_sum(const PeriodicCell&  cell,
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

    using coordinate_type = typename Kernel::coordinate_type;
    using result_type     = typename Kernel::result_type;
    detail::field_for_tensor_t<result_type> results(positions.size());

    for (std::size_t target = 0; target < positions.size(); ++target)
    {
        auto target_result = results[target];
        for (std::size_t source = 0; source < sources.size(); ++source)
        {
            coordinate_type displacement;
            for (std::size_t axis = 0; axis < coordinate_type::size; ++axis)
            {
                displacement(axis) = positions[target](axis) - positions[source](axis);
            }

            for (const auto& image : real_space_vectors(cell, displacement, cutoff))
            {
                if (target == source && detail::is_zero_vector(image))
                {
                    continue;
                }

                const auto contribution = contract(kernel.real_space(image), sources[source]);
                for (std::size_t component = 0; component < result_type::size; ++component)
                {
                    target_result.data()[component] += contribution.data()[component];
                }
            }
        }
    }
    return results;
}

}  // namespace libewald
