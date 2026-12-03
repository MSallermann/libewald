#pragma once

/**
 * @file real_space_sum.hpp
 * @brief Direct evaluation of the real-space part of an Ewald sum.
 */

#include <concepts>
#include <cstddef>
#include <libewald/kernel.hpp>
#include <libewald/lattice_vectors.hpp>
#include <libewald/neighbor_list.hpp>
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

/// @brief Return whether a Cartesian vector is exactly the origin.
inline bool is_zero_vector(const PeriodicCell::vector_type& vector) noexcept
{
    return vector(0) == 0.0 && vector(1) == 0.0 && vector(2) == 0.0;
}
}  // namespace detail

namespace detail
{
/**
 * @brief Evaluate the direct real-space Ewald contribution using candidates.
 * @tparam Kernel Analytical Ewald kernel compatible with tensor contraction.
 * @tparam PositionField Owning field or field view matching the kernel coordinate type.
 * @tparam SourceField Owning field or field view matching the kernel source type.
 * @tparam NeighborList Candidate source-index provider.
 * @param cell Periodic simulation cell.
 * @param kernel Analytical kernel containing the Ewald splitting parameters.
 * @param positions Tensor field of Cartesian particle positions.
 * @param sources Tensor field of source values carried by the particles.
 * @param cutoff Positive finite spherical real-space cutoff.
 * @param neighbors Duplicate-free candidate source indices for each target.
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
 * Nonzero periodic images of a particle remain part of the sum.
 */
template <RealSpaceSummationKernel Kernel,
          TensorFieldArgument      PositionField,
          TensorFieldArgument      SourceField,
          RealSpaceNeighborList    NeighborList>
    requires(field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto real_space_sum_with_neighbors(const PeriodicCell&  cell,
                                                 const Kernel&        kernel,
                                                 const PositionField& positions,
                                                 const SourceField&   sources,
                                                 double               cutoff,
                                                 const NeighborList&  neighbors)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
{
    validate_cutoff(cutoff);
    if (positions.size() != sources.size())
    {
        throw std::invalid_argument("Position and source counts must match");
    }
    if (neighbors.particle_count() != positions.size())
    {
        throw std::invalid_argument("Neighbor-list and field particle counts must match");
    }

    using coordinate_type = typename Kernel::coordinate_type;
    using result_type     = typename Kernel::result_type;
    field_for_tensor_t<result_type> results(positions.size());
    const auto                      translations = real_space_lattice_translations(cell, cutoff);

    for (std::size_t target = 0; target < positions.size(); ++target)
    {
        auto target_result = results[target];
        for (const std::size_t source : neighbors.neighbors(target))
        {
            coordinate_type displacement;
            for (std::size_t axis = 0; axis < coordinate_type::size; ++axis)
            {
                displacement(axis) = positions[target](axis) - positions[source](axis);
            }

            for_each_cached_real_space_vector(
                cell,
                displacement,
                translations,
                cutoff,
                [&](const auto& image)
                {
                    if (target == source && is_zero_vector(image))
                    {
                        return;
                    }

                    const auto contribution = contract(kernel.real_space(image), sources[source]);
                    for (std::size_t component = 0; component < result_type::size; ++component)
                    {
                        target_result.data()[component] += contribution.data()[component];
                    }
                });
        }
    }
    return results;
}
}  // namespace detail

/**
 * @brief Evaluate the direct real-space contribution using caller-provided candidates.
 * @param cell Periodic simulation cell.
 * @param kernel Analytical kernel containing the Ewald splitting parameters.
 * @param positions Tensor field of Cartesian particle positions.
 * @param sources Tensor field of source values carried by the particles.
 * @param cutoff Positive finite spherical real-space cutoff.
 * @tparam NeighborList Candidate source-index provider satisfying
 * ``RealSpaceNeighborList``.
 * @param neighbors Duplicate-free candidate source indices for each target.
 *
 * The provider is only a broad-phase filter. Periodic images and the exact
 * spherical cutoff are still handled by libewald.
 * Pass ``AllPairsNeighborList(positions.size())`` for the unfiltered direct
 * path.
 */
template <detail::RealSpaceSummationKernel Kernel,
          detail::TensorFieldArgument      PositionField,
          detail::TensorFieldArgument      SourceField,
          RealSpaceNeighborList            NeighborList>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto real_space_sum(const PeriodicCell&  cell,
                                  const Kernel&        kernel,
                                  const PositionField& positions,
                                  const SourceField&   sources,
                                  double               cutoff,
                                  const NeighborList&  neighbors)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
{
    return detail::real_space_sum_with_neighbors(
        cell, kernel, positions, sources, cutoff, neighbors);
}

}  // namespace libewald
