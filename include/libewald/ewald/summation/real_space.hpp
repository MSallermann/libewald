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
#include <libewald/ewald/evaluation/field.hpp>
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
/// @brief Default observer, optimized away when pair observables are not requested.
struct IgnoreRealSpacePairs
{
    struct value_type
    {
    };
    template <class Coordinate, class Value>
    LIBEWALD_HOST_DEVICE void accumulate(
        std::size_t, std::size_t, const Coordinate&, const Value&, value_type&) const noexcept
    {
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t, const value_type&) const noexcept {}
};

// Accumulate one target using identical neighbor, image, and contraction logic
// on every backend. Existing direct/PME paths add to their results; the prepared
// real-space plan clears each target before calling this function.
template <class Kernel,
          class Positions,
          class Sources,
          class Neighbors,
          class Layout,
          class Result,
          class ObservePair>
LIBEWALD_HOST_DEVICE void accumulate_real_space_target(
    const PeriodicCell<kernel_scalar_t<Kernel>>& cell,
    const Kernel&                                kernel,
    kernel_scalar_t<Kernel>                      cutoff,
    const Positions&                             positions,
    const Sources&                               sources,
    const Neighbors&                             neighbors,
    std::size_t                                  target,
    const Layout&                                layout,
    Result                                       result,
    const ObservePair&                           observe_pair)
{
    using result_type    = typename Kernel::result_type;
    const auto offsets   = logical_offsets<0, result_type::rank>(result);
    const auto add_image = [&](std::size_t source, const auto& image)
    {
        typename Kernel::real_space_operator_type op;
        kernel.real_space(image, kernel_output(op));
        const auto value = contract_real_space_value(kernel, op, sources[source], layout);
        observe_pair(target, source, image, value);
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
                                 result,
                                 [](auto, auto, const auto&, const auto&) {});
}

template <class Kernel,
          class Positions,
          class Sources,
          class Neighbors,
          class Results,
          class Executor,
          class Layout          = NoPreparedContractionLayout,
          bool Add              = false,
          class PairAccumulator = IgnoreRealSpacePairs>
struct RealSpaceTarget
{
    using Real = kernel_scalar_t<Kernel>;
    PeriodicCell<Real>                                              cell;
    typename ExecutionMemory<Executor>::template Capture<Kernel>    kernel;
    Real                                                            cutoff;
    Positions                                                       positions;
    Sources                                                         sources;
    typename ExecutionMemory<Executor>::template Capture<Neighbors> neighbors;
    Results                                                         results;
    Layout                                                          layout;
    PairAccumulator                                                 pairs{};

    LIBEWALD_HOST_DEVICE void operator()(std::size_t target) const
    {
        // Accumulate in thread-local storage, then scatter once into the possibly
        // strided output. In particular, avoid a global write for every GPU pair.
        typename Kernel::result_type         total;
        typename PairAccumulator::value_type pair_total{};
        accumulate_real_space_target(
            cell,
            kernel,
            cutoff,
            positions,
            sources,
            neighbors,
            target,
            layout,
            total.view(),
            [&](std::size_t i, std::size_t j, const auto& image, const auto& value)
            { pairs.accumulate(i, j, image, value, pair_total); });
        pairs.store(target, pair_total);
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

/**
 * @brief Evaluate real-space fields and optional pair observables in one traversal.
 *
 * The typed accumulator supplies value_type, accumulate(target, source, image,
 * contracted_value, total), and store(target, total). Each target owns a
 * value-initialized total; store is called once, even for an empty row. Callbacks
 * run in the executor's execution space and must not throw. Different targets
 * run concurrently; store must write disjoint storage (reduce it afterwards).
 *
 * image is the exact source-to-target periodic displacement, including the
 * neighbor entry's translation. contracted_value is the same kernel result
 * added to the field, before summation over sources. No pair weight is applied.
 * Full directed lists are required: energy/virial observers normally apply 1/2,
 * whereas target forces do not. Half lists are not supported. Nonzero self
 * images are included; only the zero-image self interaction is excluded.
 *
 * Neighbors must already contain a translation table (including for all-pairs
 * lists). Views, neighbor storage, and accumulator bindings must remain valid
 * until executor completion and must not alias field output. WriteMode controls
 * only the field; the accumulator defines its own store/add semantics. This
 * function neither allocates nor synchronizes and evaluates no other Ewald stage.
 */
template <detail::RealSpaceSummationKernel Kernel,
          detail::TensorFieldArgument      Positions,
          detail::TensorFieldArgument      Sources,
          RealSpaceNeighborList            Neighbors,
          ExecutionPolicy                  Executor,
          class PairAccumulator = detail::IgnoreRealSpacePairs>
    requires(detail::field_matches_tensor<Positions, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<Sources, typename Kernel::source_type>())
void evaluate_real_space_into(const PeriodicCell<detail::kernel_scalar_t<Kernel>>& cell,
                              const Kernel&                                        kernel,
                              detail::kernel_scalar_t<Kernel>                      cutoff,
                              const Positions&                                     positions,
                              const Sources&                                       sources,
                              detail::field_view_for_tensor_t<typename Kernel::result_type> results,
                              const Neighbors& neighbors,
                              const Executor&  executor,
                              PairAccumulator  pairs = {},
                              WriteMode        write = WriteMode::overwrite)
{
    detail::validate_cutoff(cutoff);
    if (positions.size() != sources.size() || positions.size() != results.size() ||
        positions.size() != neighbors.particle_count())
        throw std::invalid_argument("Real-space particle counts do not match");
    if (write > WriteMode::add) throw std::invalid_argument("Invalid real-space write mode");
    if (positions.size() == 0) return;
    if (!neighbors.translations() ||
        neighbors.translation_scalar_size() != sizeof(detail::kernel_scalar_t<Kernel>))
        throw std::invalid_argument("Real-space neighbors need a matching translation table");
    const auto p   = detail::borrow_field(positions);
    const auto s   = detail::borrow_field(sources);
    const auto run = [&]<class Layout>(const Layout& layout)
    {
        const auto submit = [&]<bool Add>()
        {
            executor.for_each(positions.size(),
                              detail::RealSpaceTarget<Kernel,
                                                      decltype(p),
                                                      decltype(s),
                                                      Neighbors,
                                                      decltype(results),
                                                      Executor,
                                                      Layout,
                                                      Add,
                                                      PairAccumulator>{
                                  cell, kernel, cutoff, p, s, neighbors, results, layout, pairs});
        };
        if (write == WriteMode::add)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    };
    using Operator = typename Kernel::real_space_operator_type;
    if constexpr (detail::TensorArgument<Operator> && std::default_initializable<Operator>)
        run(make_contraction_layout(Operator{}, s[0]));
    else
        run(detail::NoPreparedContractionLayout{});
}

}  // namespace libewald
