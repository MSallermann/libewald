#pragma once

#include <libewald/ewald/summation/real_space.hpp>

namespace test_support
{
using namespace libewald;

// Allocating serial fixture for tests of prepared real-space evaluation.
template <detail::RealSpaceSummationKernel Kernel,
          detail::TensorFieldArgument      PositionField,
          detail::TensorFieldArgument      SourceField,
          RealSpaceNeighborList            NeighborList>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto real_space_reference(const PeriodicCell<detail::kernel_scalar_t<Kernel>>& cell,
                                        const Kernel&                                        kernel,
                                        const PositionField&            positions,
                                        const SourceField&              sources,
                                        detail::kernel_scalar_t<Kernel> cutoff,
                                        const NeighborList&             neighbors)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
{
    detail::validate_cutoff(cutoff);
    if (positions.size() != sources.size())
    {
        throw std::invalid_argument("Position and source counts must match");
    }
    if (neighbors.particle_count() != positions.size())
    {
        throw std::invalid_argument("Neighbor-list and field particle counts must match");
    }

    using result_type = typename Kernel::result_type;
    detail::field_for_tensor_t<result_type> results(positions.size());
    const auto translations    = real_space_lattice_translations(cell, cutoff);
    const auto position_view   = detail::borrow_field(positions);
    const auto source_view     = detail::borrow_field(sources);
    const auto bound_neighbors = [&]
    {
        if constexpr (std::same_as<NeighborList, AllPairsNeighborList>)
            return neighbors.with_translations(
                translations.data(), translations.size(), sizeof(detail::kernel_scalar_t<Kernel>));
        else
            return neighbors;
    }();
    for (std::size_t target = 0; target < positions.size(); ++target)
        detail::accumulate_real_space_target(cell,
                                             kernel,
                                             cutoff,
                                             position_view,
                                             source_view,
                                             bound_neighbors,
                                             target,
                                             results[target]);
    return results;
}
}  // namespace test_support
