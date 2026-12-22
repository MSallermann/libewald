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
#include <libewald/core/real_space_tile.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/core/tensor_operations.hpp>
#include <libewald/ewald/evaluation/field.hpp>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace libewald
{
namespace summation
{
/// @brief Kernel supplying direct pair evaluation.
template <class Kernel>
concept RealSpaceSummationKernel =
    EwaldKernel<Kernel> && std::floating_point<libewald::detail::kernel_scalar_t<Kernel>> &&
    std::same_as<libewald::detail::kernel_scalar_t<Kernel>,
                 typename Kernel::source_type::value_type> &&
    std::same_as<libewald::detail::kernel_scalar_t<Kernel>,
                 typename Kernel::result_type::value_type> &&
    std::same_as<typename Kernel::coordinate_type,
                 Tensor<libewald::detail::kernel_scalar_t<Kernel>, 3>> &&
    libewald::detail::TensorArgument<typename Kernel::result_type>;

/// @brief Return whether a Cartesian vector is exactly the origin.
template <std::floating_point Real>
LIBEWALD_HOST_DEVICE inline bool is_zero_vector(const Tensor<Real, 3>& vector) noexcept
{
    return vector(0) == Real{0} && vector(1) == Real{0} && vector(2) == Real{0};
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

// Shared geometry and filtering for scalar and tiled evaluation.
template <class Real, class Positions, class Neighbors, class Visit>
LIBEWALD_HOST_DEVICE void visit_real_space_pairs(const PeriodicCell<Real>& cell,
                                                 Real                      cutoff,
                                                 const Positions&          positions,
                                                 const Neighbors&          neighbors,
                                                 std::size_t               target,
                                                 const Visit&              visit,
                                                 std::size_t               first  = 0,
                                                 std::size_t               stride = 1)
{
    static_assert(RealSpaceNeighborList<Neighbors>);
    assert(stride > 0);
    assert(neighbors.translation_scalar_size() == sizeof(Real));
    const auto* image_translations = static_cast<const Tensor<Real, 3>*>(neighbors.translations());
    const Real  cutoff_squared     = cutoff * cutoff;
    const auto  visit_image        = [&](std::size_t source, auto image, std::size_t translation)
    {
        image                       = tensor_add(image, image_translations[translation]);
        const Real distance_squared = tensor_dot(image, image);
        if (distance_squared <= cutoff_squared && (target != source || !is_zero_vector(image)))
        {
            visit(source, image);
        }
    };
    // All-pairs rows are source-major Cartesian products. Traverse that product
    // directly: no integer division for row decoding and one periodic wrapping
    // per source, even when the cutoff includes several images. Keep the same
    // source/image order and the indexed path for partitioned device rows.
    if constexpr (std::same_as<Neighbors, AllPairsNeighborList>)
        if (first == 0 && stride == 1)
        {
            for (std::size_t source = 0; source < positions.size(); ++source)
            {
                const auto image = libewald::detail::neighbor_displacement(
                    cell, positions, neighbors, target, source);
                for (std::size_t translation = 0; translation < neighbors.translation_count();
                     ++translation)
                    visit_image(source, image, translation);
            }
            return;
        }
    const auto visit_entry = [&](const auto& entry)
    {
        assert(entry.source < positions.size());
        assert(entry.translation < neighbors.translation_count());
        visit_image(entry.source,
                    libewald::detail::neighbor_displacement(
                        cell, positions, neighbors, target, entry.source),
                    entry.translation);
    };
    // Indexed providers can be partitioned without walking skipped entries.
    // Forward-only user providers keep the original sequential traversal.
    const auto row = neighbors.neighbors(target);
    if constexpr (requires {
                      row.size();
                      row[std::size_t{}];
                  })
    {
        for (std::size_t i = first; i < row.size(); i += stride) visit_entry(row[i]);
    }
    else
        for (const auto& entry : row) visit_entry(entry);
}

// Accumulate the scalar path without tile storage on either CPU or GPU.
template <class Kernel,
          class Positions,
          class Sources,
          class Neighbors,
          class Result,
          class ObservePair>
LIBEWALD_HOST_DEVICE void accumulate_real_space_target(
    const PeriodicCell<libewald::detail::kernel_scalar_t<Kernel>>& cell,
    const Kernel&                                                  kernel,
    libewald::detail::kernel_scalar_t<Kernel>                      cutoff,
    const Positions&                                               positions,
    const Sources&                                                 sources,
    const Neighbors&                                               neighbors,
    std::size_t                                                    target,
    Result                                                         result,
    const ObservePair&                                             observe_pair,
    std::size_t                                                    first  = 0,
    std::size_t                                                    stride = 1)
{
    using result_type  = typename Kernel::result_type;
    const auto offsets = libewald::detail::logical_offsets<0, result_type::rank>(result);
    visit_real_space_pairs(
        cell,
        cutoff,
        positions,
        neighbors,
        target,
        [&](std::size_t source, const auto& image)
        {
            const auto value = kernel.evaluate_real_space(image, sources[source]);
            observe_pair(target, source, image, value);
            for (std::size_t c = 0; c < result_type::size; ++c)
                result.data()[offsets[c]] += value.data()[c];
        },
        first,
        stride);
}

template <class Kernel, class Positions, class Sources, class Neighbors, class Result>
LIBEWALD_HOST_DEVICE void accumulate_real_space_target(
    const PeriodicCell<libewald::detail::kernel_scalar_t<Kernel>>& cell,
    const Kernel&                                                  kernel,
    libewald::detail::kernel_scalar_t<Kernel>                      cutoff,
    const Positions&                                               positions,
    const Sources&                                                 sources,
    const Neighbors&                                               neighbors,
    std::size_t                                                    target,
    Result                                                         result)
{
    accumulate_real_space_target(cell,
                                 kernel,
                                 cutoff,
                                 positions,
                                 sources,
                                 neighbors,
                                 target,
                                 result,
                                 [](auto, auto, const auto&, const auto&) {});
}

template <class Kernel,
          class Positions,
          class Sources,
          class Neighbors,
          class Results,
          class Executor,
          bool Add              = false,
          class PairAccumulator = IgnoreRealSpacePairs>
struct RealSpaceTarget
{
    using Real = libewald::detail::kernel_scalar_t<Kernel>;
    PeriodicCell<Real>                                                          cell;
    typename libewald::execution::Memory<Executor>::template Capture<Kernel>    kernel;
    Real                                                                        cutoff;
    Positions                                                                   positions;
    Sources                                                                     sources;
    typename libewald::execution::Memory<Executor>::template Capture<Neighbors> neighbors;
    Results                                                                     results;
    PairAccumulator                                                             pairs{};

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
            total.view(),
            [&](std::size_t i, std::size_t j, const auto& image, const auto& value)
            { pairs.accumulate(i, j, image, value, pair_total); });
        pairs.store(target, pair_total);
        auto       result = results[target];
        const auto offsets =
            libewald::detail::logical_offsets<0, Kernel::result_type::rank>(result);
        for (std::size_t component = 0; component < Kernel::result_type::size; ++component)
        {
            if constexpr (Add)
                result.data()[offsets[component]] += total.data()[component];
            else
                result.data()[offsets[component]] = total.data()[component];
        }
    }
};
// Neighbour rows are independent sums. On a device, let the executor distribute
// each row across lanes instead of assigning its entire pair loop to one thread.
// Pair observers retain their existing path: arbitrary observer state is not
// necessarily an additive tensor and must not be reduced implicitly.
template <class Kernel,
          class Positions,
          class Sources,
          class Neighbors,
          class Results,
          class Executor,
          bool        Add,
          std::size_t Partitions>
struct RealSpaceTargetSum
{
    using value_type = typename Kernel::result_type;
    RealSpaceTarget<Kernel, Positions, Sources, Neighbors, Results, Executor, Add> target;
    // The submitting executor selects one partition per native warp/wave lane.
    static constexpr std::size_t partitions = Partitions;

    LIBEWALD_HOST_DEVICE void accumulate(std::size_t row, std::size_t part, value_type& value) const
    {
        accumulate_real_space_target(
            target.cell,
            target.kernel,
            target.cutoff,
            target.positions,
            target.sources,
            target.neighbors,
            row,
            value.view(),
            [](auto, auto, const auto&, const auto&) {},
            part,
            partitions);
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t row, const value_type& value) const
    {
        auto       output  = target.results[row];
        const auto offsets = libewald::detail::logical_offsets<0, value_type::rank>(output);
        for (std::size_t c = 0; c < value_type::size; ++c)
            if constexpr (Add)
                output.data()[offsets[c]] += value.data()[c];
            else
                output.data()[offsets[c]] = value.data()[c];
    }
};

// Ordinary scalar storage, component-major within each worker's tile.
template <class TensorType>
class RealSpaceTileField
{
    using Real = typename TensorType::value_type;
    std::size_t       capacity_;
    std::vector<Real> storage_;

   public:
    explicit RealSpaceTileField(std::size_t capacity) : capacity_(capacity)
    {
        if (capacity >
            static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / TensorType::size)
            throw std::length_error("Real-space tile storage exceeds supported size");
        storage_.resize(capacity * TensorType::size);
    }
    auto view(std::size_t count)
    {
        assert(count <= capacity_);
        using View = libewald::detail::field_view_for_tensor_t<TensorType>;
        std::array<std::ptrdiff_t, TensorType::rank + 1> strides{};
        strides[0] = 1;
        auto pitch = static_cast<std::ptrdiff_t>(capacity_);
        for (std::size_t axis = TensorType::rank; axis > 0; --axis)
        {
            strides[axis] = pitch;
            pitch *= static_cast<std::ptrdiff_t>(TensorType::extents[axis - 1]);
        }
        return View(storage_.data(), count, strides);
    }
};

template <class Kernel>
struct RealSpaceTileScratch
{
    RealSpaceTileField<typename Kernel::coordinate_type> displacements;
    RealSpaceTileField<typename Kernel::source_type>     sources;
    RealSpaceTileField<typename Kernel::result_type>     results;
    std::vector<std::size_t>                             source_indices;
    explicit RealSpaceTileScratch(std::size_t capacity)
        : displacements(capacity), sources(capacity), results(capacity), source_indices(capacity)
    {
    }
};

template <bool Add,
          class Kernel,
          class Positions,
          class Sources,
          class Neighbors,
          class Results,
          class Executor,
          class PairAccumulator = IgnoreRealSpacePairs>
void submit_real_space_targets(const PeriodicCell<libewald::detail::kernel_scalar_t<Kernel>>& cell,
                               const Kernel&                             kernel,
                               libewald::detail::kernel_scalar_t<Kernel> cutoff,
                               const Positions&                          positions,
                               const Sources&                            sources,
                               const Neighbors&                          neighbors,
                               Results                                   results,
                               const Executor&                           executor,
                               PairAccumulator                           pairs = {})
{
    if constexpr (HostExecutionPolicy<Executor> &&
                  libewald::detail::HostRealSpaceTileKernel<Kernel>)
    {
        if (positions.empty()) return;
        const auto capacity = libewald::detail::preferred_real_space_tile_size(kernel);
        if (capacity == 0) throw std::invalid_argument("Real-space tile size must be positive");
        // Allocate before entering worker callbacks; reuse across all their targets.
        std::vector<RealSpaceTileScratch<Kernel>> scratch;
        scratch.reserve(executor.concurrency());
        for (std::size_t worker = 0; worker < executor.concurrency(); ++worker)
            scratch.emplace_back(capacity);
        executor.for_each_worker(
            positions.size(),
            [&](std::size_t target, std::size_t worker)
            {
                auto&                                tile = scratch[worker];
                const auto                           r    = tile.displacements.view(capacity);
                const auto                           s    = tile.sources.view(capacity);
                typename Kernel::result_type         total{};
                typename PairAccumulator::value_type pair_total{};
                std::size_t                          count = 0;
                const auto                           flush = [&]
                {
                    if (count == 0) return;
                    libewald::detail::const_field_view_for_tensor_t<
                        typename Kernel::coordinate_type>
                        input_r = tile.displacements.view(count);
                    libewald::detail::const_field_view_for_tensor_t<typename Kernel::source_type>
                               input_s = tile.sources.view(count);
                    const auto output  = tile.results.view(count);
                    libewald::detail::evaluate_real_space_tile(kernel, input_r, input_s, output);
                    for (std::size_t pair = 0; pair < count; ++pair)
                    {
                        typename Kernel::coordinate_type image;
                        typename Kernel::result_type     value;
                        for (std::size_t axis = 0; axis < 3; ++axis) image(axis) = r(pair, axis);
                        const auto field = output[pair];
                        const auto offsets =
                            libewald::detail::logical_offsets<0, Kernel::result_type::rank>(field);
                        for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                        {
                            value.data()[c] = field.data()[offsets[c]];
                            total.data()[c] += value.data()[c];
                        }
                        pairs.accumulate(
                            target, tile.source_indices[pair], image, value, pair_total);
                    }
                    count = 0;
                };
                visit_real_space_pairs(
                    cell,
                    cutoff,
                    positions,
                    neighbors,
                    target,
                    [&](std::size_t source, const auto& image)
                    {
                        for (std::size_t axis = 0; axis < 3; ++axis) r(count, axis) = image(axis);
                        const auto src = sources[source];
                        const auto dst = s[count];
                        const auto src_offsets =
                            libewald::detail::logical_offsets<0, Kernel::source_type::rank>(src);
                        const auto dst_offsets =
                            libewald::detail::logical_offsets<0, Kernel::source_type::rank>(dst);
                        for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
                            dst.data()[dst_offsets[c]] = src.data()[src_offsets[c]];
                        tile.source_indices[count] = source;
                        if (++count == capacity) flush();
                    });
                flush();
                pairs.store(target, pair_total);
                const auto output = results[target];
                const auto offsets =
                    libewald::detail::logical_offsets<0, Kernel::result_type::rank>(output);
                for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                    if constexpr (Add)
                        output.data()[offsets[c]] += total.data()[c];
                    else
                        output.data()[offsets[c]] = total.data()[c];
            });
    }
    else if constexpr (!HostExecutionPolicy<Executor> && SumExecutionPolicy<Executor> &&
                       std::same_as<PairAccumulator, IgnoreRealSpacePairs> && requires {
                           neighbors.neighbors(std::size_t{}).size();
                           neighbors.neighbors(std::size_t{})[std::size_t{}];
                       })
    {
        dispatch_sum_partitions(
            executor,
            [&](auto width)
            {
                using Task = RealSpaceTargetSum<Kernel,
                                                Positions,
                                                Sources,
                                                Neighbors,
                                                Results,
                                                Executor,
                                                Add,
                                                decltype(width)::value>;
                executor.reduce_sum(
                    positions.size(),
                    Task::partitions,
                    Task{{cell, kernel, cutoff, positions, sources, neighbors, results, {}}});
            });
    }
    else
        executor.for_each(positions.size(),
                          RealSpaceTarget<Kernel,
                                          Positions,
                                          Sources,
                                          Neighbors,
                                          Results,
                                          Executor,
                                          Add,
                                          PairAccumulator>{
                              cell, kernel, cutoff, positions, sources, neighbors, results, pairs});
}
}  // namespace summation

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
 * only the field; the accumulator defines its own store/add semantics. The scalar
 * path neither allocates nor synchronizes; host tiling allocates worker scratch
 * once per call and evaluates no other Ewald stage.
 */
template <libewald::summation::RealSpaceSummationKernel Kernel,
          libewald::detail::TensorFieldArgument         Positions,
          libewald::detail::TensorFieldArgument         Sources,
          RealSpaceNeighborList                         Neighbors,
          ExecutionPolicy                               Executor,
          class PairAccumulator = libewald::summation::IgnoreRealSpacePairs>
    requires(
        libewald::detail::field_matches_tensor<Positions, typename Kernel::coordinate_type>() &&
        libewald::detail::field_matches_tensor<Sources, typename Kernel::source_type>())
void evaluate_real_space_into(
    const PeriodicCell<libewald::detail::kernel_scalar_t<Kernel>>&          cell,
    const Kernel&                                                           kernel,
    libewald::detail::kernel_scalar_t<Kernel>                               cutoff,
    const Positions&                                                        positions,
    const Sources&                                                          sources,
    libewald::detail::field_view_for_tensor_t<typename Kernel::result_type> results,
    const Neighbors&                                                        neighbors,
    const Executor&                                                         executor,
    PairAccumulator                                                         pairs = {},
    WriteMode write = WriteMode::overwrite)
{
    libewald::detail::validate_cutoff(cutoff);
    if (positions.size() != sources.size() || positions.size() != results.size() ||
        positions.size() != neighbors.particle_count())
        throw std::invalid_argument("Real-space particle counts do not match");
    if (write > WriteMode::add) throw std::invalid_argument("Invalid real-space write mode");
    if (positions.size() == 0) return;
    libewald::detail::validate_real_space_neighbors<libewald::detail::kernel_scalar_t<Kernel>>(
        neighbors, positions.size());
    const auto p      = libewald::detail::borrow_field(positions);
    const auto s      = libewald::detail::borrow_field(sources);
    const auto submit = [&]<bool Add>()
    {
        libewald::summation::submit_real_space_targets<Add>(
            cell, kernel, cutoff, p, s, neighbors, results, executor, pairs);
    };
    if (write == WriteMode::add)
        submit.template operator()<true>();
    else
        submit.template operator()<false>();
}

}  // namespace libewald
