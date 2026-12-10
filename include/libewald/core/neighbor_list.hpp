#pragma once

/**
 * @file core/neighbor_list.hpp
 * @brief Pluggable real-space neighbor-list providers.
 */

#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <libewald/core/execution.hpp>
#include <libewald/core/lattice_vectors.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/detail/execution_storage.hpp>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace libewald
{
namespace detail
{
template <class NeighborList>
using neighbor_range_t = decltype(std::declval<const NeighborList&>().neighbors(std::size_t{}));
}

/**
 * @brief Concept for a real-space candidate-neighbor provider.
 *
 * A provider contains one duplicate-free source-index range for each target
 * particle. The indices identify particles, not periodic images. libewald
 * performs periodic-image enumeration and the exact cutoff test after the
 * provider returns its candidates.
 */
template <class NeighborList>
concept RealSpaceNeighborList =
    requires(const NeighborList& list, std::size_t target) {
        { list.particle_count() } -> std::convertible_to<std::size_t>;
        { list.neighbors(target) };
    } && std::ranges::input_range<detail::neighbor_range_t<NeighborList>> &&
    std::convertible_to<std::ranges::range_reference_t<detail::neighbor_range_t<NeighborList>>,
                        std::size_t>;

namespace detail
{
// One range serves explicit CSR indices and implicit all-pairs rows. Unlike
// std::span/std::views::iota, its iteration is callable from CUDA device code.
struct NeighborRange
{
    struct Iterator
    {
        using value_type             = std::size_t;
        using difference_type        = std::ptrdiff_t;
        using iterator_concept       = std::forward_iterator_tag;
        const std::size_t*   indices = nullptr;
        std::size_t          index   = 0;
        LIBEWALD_HOST_DEVICE std::size_t operator*() const
        {
            return indices ? indices[index] : index;
        }
        LIBEWALD_HOST_DEVICE Iterator& operator++()
        {
            ++index;
            return *this;
        }
        LIBEWALD_HOST_DEVICE Iterator operator++(int)
        {
            auto previous = *this;
            ++*this;
            return previous;
        }
        LIBEWALD_HOST_DEVICE bool operator==(const Iterator& other) const = default;
    };
    const std::size_t*            indices;
    std::size_t                   first, last;
    LIBEWALD_HOST_DEVICE Iterator begin() const { return {indices, first}; }
    LIBEWALD_HOST_DEVICE Iterator end() const { return {indices, last}; }
    LIBEWALD_HOST_DEVICE std::size_t size() const { return last - first; }
};
}  // namespace detail

/**
 * @brief Borrowed CSR neighbor rows, usable on CPU or GPU.
 *
 * Offsets has particle_count + 1 entries, starts at zero, and is nondecreasing.
 * Indices contains offsets[particle_count] valid source indices. Each row is a
 * full directed candidate list with no duplicates, not a half list. Include
 * the target itself whenever periodic self images can contribute.
 * Pointers must be accessible to the selected executor. No copies or validation
 * of individual indices are performed. Owners must outlive queued evaluations.
 */
class NeighborListView
{
   public:
    /// @brief Borrow CSR storage; even an empty list has one zero offset.
    LIBEWALD_HOST_DEVICE NeighborListView(const std::size_t* offsets,
                                          const std::size_t* indices,
                                          std::size_t        particle_count) noexcept
        : offsets_(offsets), indices_(indices), count_(particle_count)
    {
    }
    /// @brief Return the number of target rows.
    [[nodiscard]] LIBEWALD_HOST_DEVICE std::size_t particle_count() const noexcept
    {
        return count_;
    }
    /// @brief Return a device-callable range of source indices for a target.
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto neighbors(std::size_t target) const noexcept
    {
        assert(target < count_);
        return detail::NeighborRange{indices_, offsets_[target], offsets_[target + 1]};
    }

    /// @brief Borrow CSR row offsets in executor-accessible memory.
    const std::size_t* offsets() const noexcept { return offsets_; }
    /// @brief Borrow CSR source indices in executor-accessible memory.
    const std::size_t* indices() const noexcept { return indices_; }

   private:
    const std::size_t* offsets_;
    const std::size_t* indices_;
    std::size_t        count_;
};

/** @brief Allocation-free unfiltered neighbor provider for either executor. */
class AllPairsNeighborList
{
   public:
    /// @brief Construct a provider representing particle_count targets and sources.
    LIBEWALD_HOST_DEVICE explicit AllPairsNeighborList(std::size_t particle_count) noexcept
        : count_(particle_count)
    {
    }
    /// @brief Return the number of target rows.
    [[nodiscard]] LIBEWALD_HOST_DEVICE std::size_t particle_count() const noexcept
    {
        return count_;
    }
    /// @brief Return all source indices for a target, including the target itself.
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto neighbors(std::size_t target) const noexcept
    {
        assert(target < count_);
        return detail::NeighborRange{nullptr, 0, count_};
    }

   private:
    std::size_t count_;
};

namespace detail
{
// Count and fill use the same search, preserving row order on both backends.
template <bool Fill, class Real, class Positions>
struct BuildVerletRow
{
    PeriodicCell<Real>     cell;
    Positions              positions;
    const Tensor<Real, 3>* translations;
    std::size_t            translation_count;
    Real                   cutoff;
    std::size_t*           counts;
    const std::size_t*     offsets;
    std::size_t*           indices;

    LIBEWALD_HOST_DEVICE void operator()(std::size_t target) const
    {
        std::size_t output = 0;
        if constexpr (Fill) output = offsets[target];
        for (std::size_t source = 0; source < positions.size(); ++source)
        {
            Tensor<Real, 3> displacement;
            for (std::size_t axis = 0; axis < 3; ++axis)
                displacement(axis) = positions(target, axis) - positions(source, axis);
            if (visit_cached_images(cell,
                                    displacement,
                                    translations,
                                    translation_count,
                                    cutoff,
                                    [](const auto&) { return true; }))
            {
                if constexpr (Fill) indices[output] = source;
                ++output;
            }
        }
        if constexpr (!Fill) counts[target] = output;
    }
};

template <class Real, class Positions>
struct CopyReferencePosition
{
    Positions                 positions;
    TensorFieldView<Real, 3>  reference;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t particle) const
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
            reference(particle, axis) = positions(particle, axis);
    }
};

template <class Real, class Positions>
struct CheckVerletMovement
{
    PeriodicCell<Real>             cell;
    Positions                      positions;
    TensorFieldView<const Real, 3> reference;
    Real                           limit;
    unsigned*                      flags;
    LIBEWALD_HOST_DEVICE void      operator()(std::size_t particle) const
    {
        Tensor<Real, 3> displacement;
        for (std::size_t axis = 0; axis < 3; ++axis)
            displacement(axis) = positions(particle, axis) - reference(particle, axis);
        flags[particle] = vector_norm(centered_displacement(cell, displacement)) > limit;
    }
};
}  // namespace detail

/**
 * @brief Reusable Verlet list with storage and parallel work selected by Executor.
 * @tparam Real Floating-point precision of positions and geometry.
 * @tparam Executor OpenMPExecutor, SerialExecutor, or CudaExecutor.
 *
 * Both backends count and fill the same full directed CSR rows. A pair is a
 * candidate if any periodic image lies within cutoff + skin. Construction is
 * currently O(N^2); evaluation visits only the stored candidates. Self indices
 * are retained to support noncentral periodic images.
 *
 * Rebuilding is explicit and may allocate. Evaluation through view() and
 * needs_rebuild() reuse storage. CUDA checks synchronize to return a host bool;
 * neither checking nor evaluation transfers particle positions to the host.
 * Both rebuild() and needs_rebuild() take an explicit executor; none is stored.
 * Do not call needs_rebuild concurrently on the same list (it reuses scratch).
 */
template <std::floating_point Real = double, ExecutionPolicy Executor = OpenMPExecutor>
class VerletNeighborList
{
    using Backend = detail::ExecutionStorage<Executor>;
    template <class T>
    using Buffer = typename Backend::template Buffer<T>;

   public:
    /// @brief Construct an unprepared list.
    VerletNeighborList() = default;

    /**
     * @brief Build candidate rows using the selected executor and memory space.
     * @param cell Periodic simulation cell.
     * @param positions Cartesian positions, owning host field or borrowed field view.
     * @param cutoff Positive finite exact evaluation cutoff.
     * @param skin Finite nonnegative extra radius.
     * @param executor Execution context for construction; not retained by the list.
     *
     * CUDA preparation waits for completion before returning. Finish outstanding
     * uses of view() before rebuilding or destroying the owner, establishing
     * cross-stream dependencies explicitly when needed.
     */
    template <detail::TensorFieldArgument PositionField>
        requires(detail::field_matches_tensor<PositionField, Tensor<Real, 3>>())
    void rebuild(const PeriodicCell<Real>& cell,
                 const PositionField&      positions,
                 Real                      cutoff,
                 Real                      skin,
                 const Executor&           executor)
    {
        detail::validate_cutoff(cutoff);
        if (!(skin >= Real{0}) || !std::isfinite(skin))
            throw std::invalid_argument("Verlet neighbor-list skin must be finite and nonnegative");
        const Real candidate_cutoff = cutoff + skin;
        detail::validate_cutoff(candidate_cutoff);
        const auto count = positions.size();
        // Bound both worst-case CSR size and component storage before allocation.
        if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()) - 1 ||
            (count != 0 && count > std::numeric_limits<std::size_t>::max() / count))
            throw std::length_error("Verlet neighbor-list particle count exceeds supported size");

        Backend::synchronize(executor);
        auto translations =
            Backend::upload(real_space_lattice_translations(cell, candidate_cutoff), executor);
        auto borrowed  = detail::borrow_field(positions);
        auto reference = Backend::template allocate<Real>(count * 3, executor);
        auto counts    = Backend::template allocate<std::size_t>(count, executor);
        auto offsets   = Backend::template allocate<std::size_t>(count + 1, executor);
        Backend::for_each(count,
                          detail::CopyReferencePosition<Real, decltype(borrowed)>{
                              borrowed, TensorFieldView<Real, 3>(reference.data(), count)},
                          executor);
        Backend::for_each(
            count,
            detail::BuildVerletRow<false, Real, decltype(borrowed)>{cell,
                                                                    borrowed,
                                                                    translations.data(),
                                                                    translations.size(),
                                                                    candidate_cutoff,
                                                                    counts.data(),
                                                                    nullptr,
                                                                    nullptr},
            executor);
        const auto index_count = Backend::scan(counts, offsets, executor);
        auto       indices     = Backend::template allocate<std::size_t>(index_count, executor);
        Backend::for_each(
            count,
            detail::BuildVerletRow<true, Real, decltype(borrowed)>{cell,
                                                                   borrowed,
                                                                   translations.data(),
                                                                   translations.size(),
                                                                   candidate_cutoff,
                                                                   nullptr,
                                                                   offsets.data(),
                                                                   indices.data()},
            executor);
        typename Backend::MovementCheck movement(count, executor);
        Backend::synchronize(executor);
        // Commit only after all preparation succeeds; old views are now invalidated.
        reference_ = std::move(reference);
        offsets_   = std::move(offsets);
        indices_   = std::move(indices);
        movement_  = std::move(movement);
        cell_      = cell;
        cutoff_    = cutoff;
        skin_      = skin;
        count_     = count;
    }

    /** @brief Check cell, count, cutoff, and maximum displacement against half the skin.
     * Periodically wrapped coordinates are supported. Conservatively reports a
     * rebuild for displacement outside the centered fractional-cell bound.
     * @param cell Current periodic cell.
     * @param positions Current positions in the executor's accessible memory.
     * @param cutoff Requested exact real-space cutoff.
     * @param executor Execution context for the check; must access the list's storage.
     * @note Order pending position updates before this check. When changing CUDA
     * streams, establish dependencies explicitly. Metadata-only checks do not wait.
     */
    template <detail::TensorFieldArgument PositionField>
        requires(detail::field_matches_tensor<PositionField, Tensor<Real, 3>>())
    [[nodiscard]] bool needs_rebuild(const PeriodicCell<Real>& cell,
                                     const PositionField&      positions,
                                     Real                      cutoff,
                                     const Executor&           executor) const
    {
        if (!cell_ || positions.size() != count_ || cutoff != cutoff_) return true;
        for (std::size_t component = 0; component < 9; ++component)
            if (cell.lattice().data()[component] != cell_->lattice().data()[component]) return true;
        Backend::validate(reference_, executor);
        auto borrowed = detail::borrow_field(positions);
        Backend::for_each(count_,
                          detail::CheckVerletMovement<Real, decltype(borrowed)>{
                              cell,
                              borrowed,
                              TensorFieldView<const Real, 3>(reference_.data(), count_),
                              Real{0.5} * skin_,
                              movement_->flags.data()},
                          executor);
        return Backend::any_flag(*movement_, executor);
    }

    /// @brief Borrow CSR rows in the executor's memory space; invalidated by rebuild.
    [[nodiscard]] NeighborListView view() const noexcept
    {
        return {offsets_.data(), indices_.data(), count_};
    }
    /// @brief Return the number of particles represented by this list.
    [[nodiscard]] std::size_t particle_count() const noexcept { return count_; }
    /// @brief Return the configured skin distance.
    [[nodiscard]] Real skin() const noexcept { return skin_; }
    /// @brief Return a row; only dereference it in the executor's memory space.
    [[nodiscard]] auto neighbors(std::size_t target) const noexcept
    {
        return view().neighbors(target);
    }

   private:
    std::optional<PeriodicCell<Real>>                      cell_;
    Buffer<Real>                                           reference_;
    Buffer<std::size_t>                                    offsets_, indices_;
    mutable std::optional<typename Backend::MovementCheck> movement_;
    Real                                                   cutoff_ = Real{0}, skin_ = Real{0};
    std::size_t                                            count_ = 0;
};

static_assert(RealSpaceNeighborList<AllPairsNeighborList>);
static_assert(RealSpaceNeighborList<NeighborListView>);
}  // namespace libewald
