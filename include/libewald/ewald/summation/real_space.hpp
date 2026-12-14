#pragma once

/**
 * @file ewald/summation/real_space.hpp
 * @brief Direct evaluation of the real-space part of an Ewald sum.
 */

#include <concepts>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/kernel_batch.hpp>
#include <libewald/core/lattice_vectors.hpp>
#include <libewald/core/neighbor_list.hpp>
#include <libewald/core/periodic_cell.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/ewald/evaluation/field.hpp>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace libewald
{
namespace detail
{
/// @brief Kernel supplying direct pair evaluation.
template <class Kernel>
concept RealSpaceSummationKernel =
    EwaldKernel<Kernel> && std::floating_point<detail::kernel_scalar_t<Kernel>> &&
    std::same_as<detail::kernel_scalar_t<Kernel>, typename Kernel::source_type::value_type> &&
    std::same_as<detail::kernel_scalar_t<Kernel>, typename Kernel::result_type::value_type> &&
    std::same_as<typename Kernel::coordinate_type, Tensor<detail::kernel_scalar_t<Kernel>, 3>> &&
    TensorArgument<typename Kernel::result_type>;

/// @brief Return whether a Cartesian vector is exactly the origin.
template <std::floating_point Real>
LIBEWALD_HOST_DEVICE inline bool is_zero_vector(const Tensor<Real, 3>& vector) noexcept
{
    return vector(0) == Real{0} && vector(1) == Real{0} && vector(2) == Real{0};
}

// Most candidates need only a squared-distance comparison. Near the boundary,
// retain the original robust norm and its rounding behavior. Extremely large
// or small cutoffs also use that path, avoiding overflow/underflow ambiguity.
template <std::floating_point Real>
class SphericalCutoff
{
    Real radius_, lower_squared_, upper_squared_;
    bool use_squared_;

   public:
    LIBEWALD_HOST_DEVICE explicit SphericalCutoff(Real radius) noexcept : radius_(radius)
    {
        const Real margin  = Real{16} * std::numeric_limits<Real>::epsilon();
        const Real minimum = std::sqrt(std::numeric_limits<Real>::min());
        const Real maximum = std::sqrt(std::numeric_limits<Real>::max() / (Real{1} + margin));
        use_squared_       = radius >= minimum && radius < maximum;
        lower_squared_ = upper_squared_ = Real{0};
        if (use_squared_)
        {
            const Real squared = radius * radius;
            lower_squared_     = squared * (Real{1} - margin);
            upper_squared_     = squared * (Real{1} + margin);
        }
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE bool contains(const Tensor<Real, 3>& image) const noexcept
    {
        if (use_squared_)
        {
            const Real squared = image(0) * image(0) + image(1) * image(1) + image(2) * image(2);
            if (squared < lower_squared_) return true;
            if (squared > upper_squared_) return false;
        }
        return vector_norm(image) <= radius_;
    }
};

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

// Shared geometry and filtering for scalar and batched evaluation.
template <class Real, class Positions, class Neighbors, class Visit>
LIBEWALD_HOST_DEVICE void visit_real_space_pairs(const PeriodicCell<Real>& cell,
                                                 Real                      cutoff,
                                                 const Positions&          positions,
                                                 const Neighbors&          neighbors,
                                                 std::size_t               target,
                                                 const Visit&              visit)
{
    static_assert(RealSpaceNeighborList<Neighbors>);
    assert(neighbors.translation_scalar_size() == sizeof(Real));
    const auto* image_translations = static_cast<const Tensor<Real, 3>*>(neighbors.translations());
    const SphericalCutoff<Real> sphere(cutoff);
    for (const auto& entry : neighbors.neighbors(target))
    {
        const std::size_t source = entry.source;
        assert(source < positions.size());
        assert(entry.translation < neighbors.translation_count());
        Tensor<Real, 3> displacement;
        for (std::size_t axis = 0; axis < 3; ++axis)
            displacement(axis) = positions[target](axis) - positions[source](axis);
        const auto centered = centered_displacement(cell, displacement);
        auto       image    = centered;
        for (std::size_t axis = 0; axis < 3; ++axis)
            image(axis) += image_translations[entry.translation](axis);
        if (sphere.contains(image) && (target != source || !is_zero_vector(image)))
        {
            visit(source, image);
        }
    }
}

// Accumulate the scalar path without batch storage on either CPU or GPU.
template <class Kernel,
          class Positions,
          class Sources,
          class Neighbors,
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
    Result                                       result,
    const ObservePair&                           observe_pair)
{
    using result_type  = typename Kernel::result_type;
    const auto offsets = logical_offsets<0, result_type::rank>(result);
    visit_real_space_pairs(cell,
                           cutoff,
                           positions,
                           neighbors,
                           target,
                           [&](std::size_t source, const auto& image)
                           {
                               const auto value =
                                   kernel.evaluate_real_space(image, sources[source]);
                               observe_pair(target, source, image, value);
                               for (std::size_t c = 0; c < result_type::size; ++c)
                                   result.data()[offsets[c]] += value.data()[c];
                           });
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
    using Real = kernel_scalar_t<Kernel>;
    PeriodicCell<Real>                                              cell;
    typename ExecutionMemory<Executor>::template Capture<Kernel>    kernel;
    Real                                                            cutoff;
    Positions                                                       positions;
    Sources                                                         sources;
    typename ExecutionMemory<Executor>::template Capture<Neighbors> neighbors;
    Results                                                         results;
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
// Ordinary scalar storage, component-major within each worker's batch.
template <class TensorType>
class RealSpaceBatchField
{
    using Real = typename TensorType::value_type;
    std::size_t       capacity_;
    std::vector<Real> storage_;

   public:
    explicit RealSpaceBatchField(std::size_t capacity) : capacity_(capacity)
    {
        if (capacity >
            static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / TensorType::size)
            throw std::length_error("Real-space batch storage exceeds supported size");
        storage_.resize(capacity * TensorType::size);
    }
    auto view(std::size_t count)
    {
        assert(count <= capacity_);
        using View = field_view_for_tensor_t<TensorType>;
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
struct RealSpaceBatchScratch
{
    RealSpaceBatchField<typename Kernel::coordinate_type> displacements;
    RealSpaceBatchField<typename Kernel::source_type>     sources;
    RealSpaceBatchField<typename Kernel::result_type>     results;
    std::vector<std::size_t>                              source_indices;
    explicit RealSpaceBatchScratch(std::size_t capacity)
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
void submit_real_space_targets(const PeriodicCell<kernel_scalar_t<Kernel>>& cell,
                               const Kernel&                                kernel,
                               kernel_scalar_t<Kernel>                      cutoff,
                               const Positions&                             positions,
                               const Sources&                               sources,
                               const Neighbors&                             neighbors,
                               Results                                      results,
                               const Executor&                              executor,
                               PairAccumulator                              pairs = {})
{
    if constexpr (HostExecutionPolicy<Executor> && BatchedRealSpaceKernel<Kernel>)
    {
        if (positions.empty()) return;
        const auto capacity = kernel.preferred_real_space_batch_size();
        if (capacity == 0) throw std::invalid_argument("Real-space batch size must be positive");
        // Allocate before entering worker callbacks; reuse across all their targets.
        std::vector<RealSpaceBatchScratch<Kernel>> scratch;
        scratch.reserve(executor.concurrency());
        for (std::size_t worker = 0; worker < executor.concurrency(); ++worker)
            scratch.emplace_back(capacity);
        executor.for_each_worker(
            positions.size(),
            [&](std::size_t target, std::size_t worker)
            {
                auto&                                batch = scratch[worker];
                const auto                           r     = batch.displacements.view(capacity);
                const auto                           s     = batch.sources.view(capacity);
                typename Kernel::result_type         total{};
                typename PairAccumulator::value_type pair_total{};
                std::size_t                          count = 0;
                const auto                           flush = [&]
                {
                    if (count == 0) return;
                    const_field_view_for_tensor_t<typename Kernel::coordinate_type> input_r =
                        batch.displacements.view(count);
                    const_field_view_for_tensor_t<typename Kernel::source_type> input_s =
                        batch.sources.view(count);
                    const auto output = batch.results.view(count);
                    kernel.evaluate_real_space_batch(input_r, input_s, output);
                    for (std::size_t pair = 0; pair < count; ++pair)
                    {
                        typename Kernel::coordinate_type image;
                        typename Kernel::result_type     value;
                        for (std::size_t axis = 0; axis < 3; ++axis) image(axis) = r(pair, axis);
                        const auto field   = output[pair];
                        const auto offsets = logical_offsets<0, Kernel::result_type::rank>(field);
                        for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                        {
                            value.data()[c] = field.data()[offsets[c]];
                            total.data()[c] += value.data()[c];
                        }
                        pairs.accumulate(
                            target, batch.source_indices[pair], image, value, pair_total);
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
                        const auto src         = sources[source];
                        const auto dst         = s[count];
                        const auto src_offsets = logical_offsets<0, Kernel::source_type::rank>(src);
                        const auto dst_offsets = logical_offsets<0, Kernel::source_type::rank>(dst);
                        for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
                            dst.data()[dst_offsets[c]] = src.data()[src_offsets[c]];
                        batch.source_indices[count] = source;
                        if (++count == capacity) flush();
                    });
                flush();
                pairs.store(target, pair_total);
                const auto output  = results[target];
                const auto offsets = logical_offsets<0, Kernel::result_type::rank>(output);
                for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                    if constexpr (Add)
                        output.data()[offsets[c]] += total.data()[c];
                    else
                        output.data()[offsets[c]] = total.data()[c];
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
 * only the field; the accumulator defines its own store/add semantics. The scalar
 * path neither allocates nor synchronizes; host batching allocates worker scratch
 * once per call and evaluates no other Ewald stage.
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
    const auto p      = detail::borrow_field(positions);
    const auto s      = detail::borrow_field(sources);
    const auto submit = [&]<bool Add>()
    {
        detail::submit_real_space_targets<Add>(
            cell, kernel, cutoff, p, s, neighbors, results, executor, pairs);
    };
    if (write == WriteMode::add)
        submit.template operator()<true>();
    else
        submit.template operator()<false>();
}

}  // namespace libewald
