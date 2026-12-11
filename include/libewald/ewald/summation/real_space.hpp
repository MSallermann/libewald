#pragma once

/**
 * @file ewald/summation/real_space.hpp
 * @brief Direct evaluation of the real-space part of an Ewald sum.
 */

#include <concepts>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/lattice_vectors.hpp>
#include <libewald/core/neighbor_list.hpp>
#include <libewald/core/periodic_cell.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/detail/kernel_contraction.hpp>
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
    EwaldKernel<Kernel> && std::floating_point<detail::kernel_scalar_t<Kernel>> &&
    std::same_as<detail::kernel_scalar_t<Kernel>, typename Kernel::source_type::value_type> &&
    std::same_as<detail::kernel_scalar_t<Kernel>, typename Kernel::result_type::value_type> &&
    std::same_as<typename Kernel::coordinate_type, Tensor<detail::kernel_scalar_t<Kernel>, 3>> &&
    TensorArgument<typename Kernel::result_type> &&
    KernelOperatorContractible<Kernel,
                               typename Kernel::real_space_operator_type,
                               typename Kernel::source_type>;

/// @brief Return whether a Cartesian vector is exactly the origin.
template <std::floating_point Real>
LIBEWALD_HOST_DEVICE inline bool is_zero_vector(const Tensor<Real, 3>& vector) noexcept
{
    return vector(0) == Real{0} && vector(1) == Real{0} && vector(2) == Real{0};
}

template <class Kernel, class Operator, class Source, class Layout>
LIBEWALD_HOST_DEVICE auto contract_real_space_value(const Kernel&   kernel,
                                                    const Operator& tensor_operator,
                                                    const Source&   source,
                                                    const Layout&   layout) ->
    typename Kernel::result_type
{
    if constexpr (std::same_as<Layout, NoPreparedContractionLayout>)
        return contract_with_kernel(kernel, tensor_operator, source);
    else
        return contract_with_kernel(kernel, tensor_operator, source, layout);
}
// Accumulate one target using identical neighbor, image, and contraction logic
// on every backend. Existing direct/PME paths add to their results; the prepared
// real-space plan clears each target before calling this function.
template <class Kernel, class Positions, class Sources, class Neighbors, class Layout, class Result>
LIBEWALD_HOST_DEVICE void accumulate_real_space_target(
    const PeriodicCell<kernel_scalar_t<Kernel>>& cell,
    const Kernel&                                kernel,
    kernel_scalar_t<Kernel>                      cutoff,
    const Positions&                             positions,
    const Sources&                               sources,
    const Neighbors&                             neighbors,
    std::size_t                                  target,
    const Layout&                                layout,
    Result                                       result)
{
    using result_type    = typename Kernel::result_type;
    const auto offsets   = logical_offsets<0, result_type::rank>(result);
    const auto add_image = [&](std::size_t source, const auto& image)
    {
        const auto value =
            contract_real_space_value(kernel, kernel.real_space(image), sources[source], layout);
        for (std::size_t component = 0; component < result_type::size; ++component)
            result.data()[offsets[component]] += value.data()[component];
    };
    static_assert(RealSpaceNeighborList<Neighbors>);
    assert(neighbors.translation_scalar_size() == sizeof(kernel_scalar_t<Kernel>));
    const auto* image_translations =
        static_cast<const typename Kernel::coordinate_type*>(neighbors.translations());
    for (const auto& entry : neighbors.neighbors(target))
    {
        const std::size_t source = entry.source;
        assert(source < sources.size());
        assert(entry.translation < neighbors.translation_count());
        typename Kernel::coordinate_type displacement;
        for (std::size_t axis = 0; axis < 3; ++axis)
            displacement(axis) = positions[target](axis) - positions[source](axis);
        const auto centered = centered_displacement(cell, displacement);
        auto       image    = centered;
        for (std::size_t axis = 0; axis < 3; ++axis)
            image(axis) += image_translations[entry.translation](axis);
        if (vector_norm(image) <= cutoff && (target != source || !is_zero_vector(image)))
        {
            add_image(source, image);
        }
    }
}

template <class Kernel, class Positions, class Sources, class Neighbors, class Result>
LIBEWALD_HOST_DEVICE void accumulate_real_space_target(
    const PeriodicCell<kernel_scalar_t<Kernel>>& cell,
    const Kernel&                                kernel,
    kernel_scalar_t<Kernel>                      cutoff,
    const Positions&                             positions,
    const Sources&                               sources,
    const Neighbors&                             neighbors,
    std::size_t                                  target,
    Result                                       result)
{
    accumulate_real_space_target(cell,
                                 kernel,
                                 cutoff,
                                 positions,
                                 sources,
                                 neighbors,
                                 target,
                                 NoPreparedContractionLayout{},
                                 result);
}

template <class Kernel,
          class Positions,
          class Sources,
          class Neighbors,
          class Results,
          class Executor,
          class Layout = NoPreparedContractionLayout,
          bool Add     = false>
struct RealSpaceTarget
{
    using Real = kernel_scalar_t<Kernel>;
    PeriodicCell<Real>                                               cell;
    typename ExecutionStorage<Executor>::template Capture<Kernel>    kernel;
    Real                                                             cutoff;
    Positions                                                        positions;
    Sources                                                          sources;
    typename ExecutionStorage<Executor>::template Capture<Neighbors> neighbors;
    Results                                                          results;
    Layout                                                           layout;

    LIBEWALD_HOST_DEVICE void operator()(std::size_t target) const
    {
        // Accumulate in thread-local storage, then scatter once into the possibly
        // strided output. In particular, avoid a global write for every GPU pair.
        typename Kernel::result_type total;
        accumulate_real_space_target(
            cell, kernel, cutoff, positions, sources, neighbors, target, layout, total.view());
        auto       result  = results[target];
        const auto offsets = logical_offsets<0, Kernel::result_type::rank>(result);
        for (std::size_t component = 0; component < Kernel::result_type::size; ++component)
        {
            if constexpr (Add)
                result.data()[offsets[component]] += total.data()[component];
            else
                result.data()[offsets[component]] = total.data()[component];
        }
    }
};
}  // namespace detail

}  // namespace libewald
