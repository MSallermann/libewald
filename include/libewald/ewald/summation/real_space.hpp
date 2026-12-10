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
// Accumulate one target using identical neighbor, image, and contraction logic
// on every backend. Existing direct/PME paths add to their results; the prepared
// real-space plan clears each target before calling this function.
template <class Kernel, class Positions, class Sources, class Neighbors, class Result>
LIBEWALD_HOST_DEVICE void accumulate_real_space_target(
    const PeriodicCell<kernel_scalar_t<Kernel>>& cell,
    const Kernel&                                kernel,
    kernel_scalar_t<Kernel>                      cutoff,
    const typename Kernel::coordinate_type*      translations,
    std::size_t                                  translation_count,
    const Positions&                             positions,
    const Sources&                               sources,
    const Neighbors&                             neighbors,
    std::size_t                                  target,
    Result                                       result)
{
    using result_type  = typename Kernel::result_type;
    const auto offsets = logical_offsets<0, result_type::rank>(result);
    for (const std::size_t source : neighbors.neighbors(target))
    {
        assert(source < sources.size());
        typename Kernel::coordinate_type displacement;
        for (std::size_t axis = 0; axis < 3; ++axis)
            displacement(axis) = positions[target](axis) - positions[source](axis);
        visit_cached_images(
            cell,
            displacement,
            translations,
            translation_count,
            cutoff,
            [&](const auto& image)
            {
                if (target != source || !is_zero_vector(image))
                {
                    const auto value =
                        contract_with_kernel(kernel, kernel.real_space(image), sources[source]);
                    for (std::size_t component = 0; component < result_type::size; ++component)
                        result.data()[offsets[component]] += value.data()[component];
                }
                return false;
            });
    }
}

template <class Kernel,
          class Positions,
          class Sources,
          class Neighbors,
          class Results,
          class Executor,
          bool Add = false>
struct RealSpaceTarget
{
    using Real = kernel_scalar_t<Kernel>;
    PeriodicCell<Real>                                               cell;
    typename ExecutionStorage<Executor>::template Capture<Kernel>    kernel;
    Real                                                             cutoff;
    const typename Kernel::coordinate_type*                          translations;
    std::size_t                                                      translation_count;
    Positions                                                        positions;
    Sources                                                          sources;
    typename ExecutionStorage<Executor>::template Capture<Neighbors> neighbors;
    Results                                                          results;

    LIBEWALD_HOST_DEVICE void operator()(std::size_t target) const
    {
        // Accumulate in thread-local storage, then scatter once into the possibly
        // strided output. In particular, avoid a global write for every GPU pair.
        typename Kernel::result_type total;
        accumulate_real_space_target(cell,
                                     kernel,
                                     cutoff,
                                     translations,
                                     translation_count,
                                     positions,
                                     sources,
                                     neighbors,
                                     target,
                                     total.view());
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
