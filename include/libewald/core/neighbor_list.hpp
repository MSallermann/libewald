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
#include <libewald/core/lattice_vectors.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/execution/algorithms.hpp>
#include <libewald/execution/host.hpp>
#include <libewald/execution/memory.hpp>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace libewald
{
namespace detail
{
template <class NeighborList>
using neighbor_range_t = decltype(std::declval<const NeighborList&>().neighbors(std::size_t{}));
}

/** @brief One source particle and one candidate Cartesian lattice translation. */
struct NeighborImage
{
    std::size_t source;
    std::size_t translation;
};

namespace detail
{
struct AllPairsNeighborImageRange
{
    struct Iterator
    {
        using value_type       = NeighborImage;
        using difference_type  = std::ptrdiff_t;
        using iterator_concept = std::forward_iterator_tag;
        std::size_t                        particle_count;
        std::size_t                        translation_count;
        std::size_t                        index;
        LIBEWALD_HOST_DEVICE NeighborImage operator*() const
        {
            return {index / translation_count, index % translation_count};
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
    std::size_t                   particle_count, translation_count;
    LIBEWALD_HOST_DEVICE Iterator begin() const { return {particle_count, translation_count, 0}; }
    LIBEWALD_HOST_DEVICE Iterator end() const
    {
        return {particle_count, translation_count, particle_count * translation_count};
    }
    LIBEWALD_HOST_DEVICE std::size_t size() const { return particle_count * translation_count; }
    /// Constant-time logical indexing lets device lanes partition a row.
    LIBEWALD_HOST_DEVICE NeighborImage operator[](std::size_t i) const
    {
        assert(i < size());
        return {i / translation_count, i % translation_count};
    }
};

struct StridedNeighborImageRange
{
    struct Iterator
    {
        using value_type                                       = NeighborImage;
        using difference_type                                  = std::ptrdiff_t;
        using iterator_concept                                 = std::forward_iterator_tag;
        const std::size_t*                 source_indices      = nullptr;
        const std::size_t*                 translation_indices = nullptr;
        std::ptrdiff_t                     source_stride       = 1;
        std::ptrdiff_t                     translation_stride  = 1;
        std::size_t                        index               = 0;
        LIBEWALD_HOST_DEVICE NeighborImage operator*() const
        {
            const auto offset = static_cast<std::ptrdiff_t>(index);
            return {source_indices[offset * source_stride],
                    translation_indices[offset * translation_stride]};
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
    const std::size_t*            source_indices;
    const std::size_t*            translation_indices;
    std::ptrdiff_t                source_stride, translation_stride;
    std::size_t                   first, last;
    LIBEWALD_HOST_DEVICE Iterator begin() const
    {
        return {source_indices, translation_indices, source_stride, translation_stride, first};
    }
    LIBEWALD_HOST_DEVICE Iterator end() const
    {
        return {source_indices, translation_indices, source_stride, translation_stride, last};
    }
    LIBEWALD_HOST_DEVICE std::size_t size() const { return last - first; }
    /// Apply the row offset before the caller's signed storage strides.
    LIBEWALD_HOST_DEVICE NeighborImage operator[](std::size_t i) const
    {
        assert(i < size());
        const auto offset = static_cast<std::ptrdiff_t>(first + i);
        return {source_indices[offset * source_stride],
                translation_indices[offset * translation_stride]};
    }
};
}  // namespace detail

/**
 * @brief Borrowed image-aware neighbor rows with configurable index strides.
 *
 * This class is a non-owning adapter for caller-provided neighbor-list
 * storage. It describes one row for every target particle. A row contains
 * ``NeighborImage`` entries; each entry selects a source particle and one
 * Cartesian periodic translation from the translation table:
 *
 * @code{.text}
 * row target 0: entries [offsets[0], offsets[1])
 * row target 1: entries [offsets[1], offsets[2])
 * ...
 * @endcode
 *
 * For an entry ``e``, the evaluator reads
 * ``source_indices[e * source_stride]`` and
 * ``translation_indices[e * translation_stride]``. The latter is an index in
 * ``translations``; it is not itself a Cartesian vector. The translation
 * table is normally generated for the neighbor-list candidate cutoff,
 * ``real_cutoff + skin``. The evaluator applies the exact cutoff again.
 *
 * ``offset_stride`` is measured between consecutive logical row offsets, so
 * the row boundaries for target ``i`` are read at
 * ``offsets[i * offset_stride]`` and
 * ``offsets[(i + 1) * offset_stride]``. All three strides are signed counts
 * of ``std::size_t`` elements, not byte strides. A negative stride is valid
 * when the supplied pointer addresses the logical first element of a reversed
 * or interleaved buffer.
 *
 * The object borrows every buffer. The caller owns the offsets, index arrays,
 * and translation table, and must keep them alive, unchanged, and accessible
 * to the selected executor until all evaluations using this object finish.
 * The constructor does not check row ordering, index bounds, or translation
 * values. Source indices must be valid for the source field passed to the
 * evaluator, and translation indices must be smaller than
 * ``translation_count``.
 */
class ExternalNeighborList
{
   public:
    /**
     * @brief Borrow raw caller-owned row, source, and translation buffers.
     *
     * @param offsets Row-boundary array. It must contain ``particle_count + 1``
     * logical values; target ``i`` uses entries at logical positions ``i`` and
     * ``i + 1``.
     * @param offset_stride Signed stride between logical values in ``offsets``,
     * measured in ``std::size_t`` elements, not bytes.
     * @param source_indices Source-particle index for each neighbor entry.
     * Entry ``e`` is read at ``source_indices[e * source_stride]``.
     * @param source_stride Signed stride between source indices, measured in
     * ``std::size_t`` elements.
     * @param translation_indices Translation-table index for each neighbor
     * entry. Entry ``e`` is read at
     * ``translation_indices[e * translation_stride]``.
     * @param translation_stride Signed stride between translation indices,
     * measured in ``std::size_t`` elements.
     * @param particle_count Number of target rows in the list.
     * @param translations Pointer to a packed table of Cartesian translation
     * vectors. Each vector occupies three ``translation_scalar_size``-byte
     * scalar values and is addressed as a ``Tensor<Real, 3>`` by the evaluator.
     * @param translation_count Number of vectors in ``translations``.
     * @param translation_scalar_size Size in bytes of one translation scalar,
     * normally ``sizeof(float)`` or ``sizeof(double)``. This parameter is not
     * a count of scalar components.
     * @param reference_positions Optional packed xyz build positions, in the same precision.
     * Cached image indices then refer to centered reference displacements plus each
     * particle's periodically wrapped movement from its reference position.
     *
     * The pointer arguments identify the logical element at index zero. This
     * makes negative strides possible, provided every address reached through
     * the corresponding stride is valid.
     */
    LIBEWALD_HOST_DEVICE ExternalNeighborList(const std::size_t* offsets,
                                              std::ptrdiff_t     offset_stride,
                                              const std::size_t* source_indices,
                                              std::ptrdiff_t     source_stride,
                                              const std::size_t* translation_indices,
                                              std::ptrdiff_t     translation_stride,
                                              std::size_t        particle_count,
                                              const void*        translations,
                                              std::size_t        translation_count,
                                              std::size_t        translation_scalar_size,
                                              const void* reference_positions = nullptr) noexcept
        : offsets_(offsets),
          offset_stride_(offset_stride),
          source_indices_(source_indices),
          source_stride_(source_stride),
          translation_indices_(translation_indices),
          translation_stride_(translation_stride),
          count_(particle_count),
          translations_(translations),
          translation_count_(translation_count),
          translation_scalar_size_(translation_scalar_size),
          reference_positions_(reference_positions)
    {
    }

    /**
     * @brief Borrow typed translation vectors and infer their scalar size.
     *
     * This overload has the same row and index-buffer layout as the raw
     * constructor, but accepts a typed contiguous table of ``Tensor<Real, 3>``
     * values and automatically supplies ``sizeof(Real)``.
     *
     * @param offsets Row-boundary array with ``particle_count + 1`` logical
     * values.
     * @param offset_stride Signed stride between row-boundary values in
     * ``std::size_t`` elements.
     * @param source_indices Source index for each logical neighbor entry.
     * @param source_stride Signed stride between source indices in
     * ``std::size_t`` elements.
     * @param translation_indices Translation-table index for each logical
     * neighbor entry.
     * @param translation_stride Signed stride between translation indices in
     * ``std::size_t`` elements.
     * @param particle_count Number of target rows.
     * @param translations Packed Cartesian translation table.
     * @param translation_count Number of translation vectors.
     */
    template <std::floating_point Real>
    LIBEWALD_HOST_DEVICE ExternalNeighborList(const std::size_t*     offsets,
                                              std::ptrdiff_t         offset_stride,
                                              const std::size_t*     source_indices,
                                              std::ptrdiff_t         source_stride,
                                              const std::size_t*     translation_indices,
                                              std::ptrdiff_t         translation_stride,
                                              std::size_t            particle_count,
                                              const Tensor<Real, 3>* translations,
                                              std::size_t            translation_count) noexcept
        : ExternalNeighborList(offsets,
                               offset_stride,
                               source_indices,
                               source_stride,
                               translation_indices,
                               translation_stride,
                               particle_count,
                               static_cast<const void*>(translations),
                               translation_count,
                               sizeof(Real))
    {
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE std::size_t particle_count() const noexcept
    {
        return count_;
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto neighbors(std::size_t target) const noexcept
    {
        assert(target < count_);
        const auto row   = static_cast<std::ptrdiff_t>(target) * offset_stride_;
        const auto first = offsets_[row];
        const auto last  = offsets_[row + offset_stride_];
        return detail::StridedNeighborImageRange{source_indices_,
                                                 translation_indices_,
                                                 source_stride_,
                                                 translation_stride_,
                                                 first,
                                                 last};
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE const void* translations() const noexcept
    {
        return translations_;
    }
    /** @brief Optional packed xyz positions fixing the origin of cached image indices.
     * Null selects images relative to the current centered pair displacement.
     * Otherwise values use the translation precision and remain alive with the rows.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE const void* reference_positions() const noexcept
    {
        return reference_positions_;
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE std::size_t translation_count() const noexcept
    {
        return translation_count_;
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE std::size_t translation_scalar_size() const noexcept
    {
        return translation_scalar_size_;
    }
    [[nodiscard]] const std::size_t* offsets() const noexcept { return offsets_; }
    [[nodiscard]] std::ptrdiff_t     offset_stride() const noexcept { return offset_stride_; }
    [[nodiscard]] const std::size_t* source_indices() const noexcept { return source_indices_; }
    [[nodiscard]] std::ptrdiff_t     source_stride() const noexcept { return source_stride_; }
    [[nodiscard]] const std::size_t* translation_indices() const noexcept
    {
        return translation_indices_;
    }
    [[nodiscard]] std::ptrdiff_t translation_stride() const noexcept { return translation_stride_; }

   private:
    const std::size_t* offsets_;
    std::ptrdiff_t     offset_stride_;
    const std::size_t* source_indices_;
    std::ptrdiff_t     source_stride_;
    const std::size_t* translation_indices_;
    std::ptrdiff_t     translation_stride_;
    std::size_t        count_;
    const void*        translations_;
    std::size_t        translation_count_;
    std::size_t        translation_scalar_size_;
    const void*        reference_positions_;
};

/**
 * @brief Allocation-free all-pairs provider bound to a translation table at evaluation time.
 *
 * The one-argument constructor is an unbound token used by ``PreparedPlan``.
 * Before launching a real-space stage, the plan binds its candidate translation
 * table with ``with_translations``. This keeps the public all-pairs call site
 * allocation-free while ensuring every real-space provider exposes image-aware
 * rows to the summation kernel.
 */
class AllPairsNeighborList
{
   public:
    /// @brief Construct an unbound provider representing particle_count targets and sources.
    LIBEWALD_HOST_DEVICE explicit AllPairsNeighborList(std::size_t particle_count) noexcept
        : count_(particle_count)
    {
    }
    /// @brief Bind the translation table used by a real-space evaluation.
    [[nodiscard]] LIBEWALD_HOST_DEVICE AllPairsNeighborList
    with_translations(const void* translations,
                      std::size_t translation_count,
                      std::size_t scalar_size) const noexcept
    {
        return {count_, translations, translation_count, scalar_size};
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE std::size_t particle_count() const noexcept
    {
        return count_;
    }
    /// @brief Return every source and bound periodic image for a target.
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto neighbors(std::size_t target) const noexcept
    {
        assert(target < count_);
        return detail::AllPairsNeighborImageRange{count_, translation_count_};
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE const void* translations() const noexcept
    {
        return translations_;
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE std::size_t translation_count() const noexcept
    {
        return translation_count_;
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE std::size_t translation_scalar_size() const noexcept
    {
        return translation_scalar_size_;
    }

   private:
    LIBEWALD_HOST_DEVICE AllPairsNeighborList(std::size_t particle_count,
                                              const void* translations,
                                              std::size_t translation_count,
                                              std::size_t scalar_size) noexcept
        : count_(particle_count),
          translations_(translations),
          translation_count_(translation_count),
          translation_scalar_size_(scalar_size)
    {
    }
    std::size_t count_;
    const void* translations_            = nullptr;
    std::size_t translation_count_       = 0;
    std::size_t translation_scalar_size_ = 0;
};

/**
 * @brief Concept for the image-aware real-space neighbor-list interface.
 *
 * Every accepted provider returns source/translation pairs and supplies the
 * translation table used by those pairs. This is the only neighbor-list
 * protocol supported by the real-space summation layer.
 */
template <class NeighborList>
concept RealSpaceNeighborList =
    requires(const NeighborList& list, std::size_t target) {
        { list.particle_count() } -> std::convertible_to<std::size_t>;
        { list.neighbors(target) };
        { list.translations() } -> std::same_as<const void*>;
        { list.translation_count() } -> std::convertible_to<std::size_t>;
        { list.translation_scalar_size() } -> std::convertible_to<std::size_t>;
    } && std::ranges::input_range<detail::neighbor_range_t<NeighborList>> &&
    std::same_as<
        std::remove_cvref_t<std::ranges::range_reference_t<detail::neighbor_range_t<NeighborList>>>,
        NeighborImage>;

namespace detail
{
/** @brief Validate translation metadata before submitting any numerical work.
 * Raw row/index contents remain the provider's responsibility, including on devices.
 */
template <std::floating_point Real, RealSpaceNeighborList Neighbors>
void validate_real_space_neighbors(const Neighbors& neighbors,
                                   std::size_t      count,
                                   bool             allow_unbound_all_pairs = false)
{
    if (neighbors.particle_count() != count)
        throw std::invalid_argument("Neighbor-list particle count does not match");
    if (count == 0) return;
    if constexpr (std::same_as<Neighbors, AllPairsNeighborList>)
        if (allow_unbound_all_pairs) return;
    if (!neighbors.translations() || neighbors.translation_scalar_size() != sizeof(Real) ||
        reinterpret_cast<std::uintptr_t>(neighbors.translations()) % alignof(Real))
        throw std::invalid_argument("Real-space neighbors need a matching translation table");
    if constexpr (requires { neighbors.reference_positions(); })
        if (reinterpret_cast<std::uintptr_t>(neighbors.reference_positions()) % alignof(Real))
            throw std::invalid_argument("Neighbor reference positions are misaligned");
}

/** @brief Keep a cached image attached to its reference pair across periodic wrapping. */
template <class Real, class Positions, class Neighbors>
LIBEWALD_HOST_DEVICE Tensor<Real, 3> neighbor_displacement(const PeriodicCell<Real>& cell,
                                                           const Positions&          positions,
                                                           const Neighbors&          neighbors,
                                                           std::size_t               target,
                                                           std::size_t               source)
{
    Tensor<Real, 3> displacement;
    if constexpr (requires { neighbors.reference_positions(); })
        if (const auto* data = static_cast<const Real*>(neighbors.reference_positions()))
        {
            Tensor<Real, 3> target_movement, source_movement;
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                displacement(axis)    = data[3 * target + axis] - data[3 * source + axis];
                target_movement(axis) = positions(target, axis) - data[3 * target + axis];
                source_movement(axis) = positions(source, axis) - data[3 * source + axis];
            }
            auto result     = centered_displacement(cell, displacement);
            target_movement = centered_displacement(cell, target_movement);
            source_movement = centered_displacement(cell, source_movement);
            for (std::size_t axis = 0; axis < 3; ++axis)
                result(axis) += target_movement(axis) - source_movement(axis);
            return result;
        }
    for (std::size_t axis = 0; axis < 3; ++axis)
        displacement(axis) = positions(target, axis) - positions(source, axis);
    return centered_displacement(cell, displacement);
}

// Count and fill use the same search, preserving row order on both backends.
template <bool Fill, class Real, class Positions>
struct BuildVerletRow
{
    PeriodicCell<Real>     cell;
    Positions              positions;
    const Tensor<Real, 3>* translations;
    std::size_t            translation_count;
    Real                   cutoff_squared;
    std::size_t*           counts;
    const std::size_t*     offsets;
    NeighborImage*         images;

    LIBEWALD_HOST_DEVICE void operator()(std::size_t target) const
    {
        std::size_t output = 0;
        if constexpr (Fill) output = offsets[target];
        for (std::size_t source = 0; source < positions.size(); ++source)
        {
            Tensor<Real, 3> displacement;
            for (std::size_t axis = 0; axis < 3; ++axis)
                displacement(axis) = positions(target, axis) - positions(source, axis);
            const auto centered = centered_displacement(cell, displacement);
            for (std::size_t image = 0; image < translation_count; ++image)
            {
                auto vector = centered;
                for (std::size_t axis = 0; axis < 3; ++axis)
                    vector(axis) += translations[image](axis);
                if (squared_norm(vector) <= cutoff_squared)
                {
                    if constexpr (Fill) images[output] = {source, image};
                    ++output;
                }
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
    Real                           limit_squared;
    unsigned*                      flags;
    LIBEWALD_HOST_DEVICE void      operator()(std::size_t particle) const
    {
        Tensor<Real, 3> displacement;
        for (std::size_t axis = 0; axis < 3; ++axis)
            displacement(axis) = positions(particle, axis) - reference(particle, axis);
        flags[particle] = squared_norm(centered_displacement(cell, displacement)) > limit_squared;
    }
};
}  // namespace detail

/**
 * @brief Reusable Verlet list with storage and parallel work selected by Executor.
 * @tparam Real Floating-point precision of positions and geometry.
 * @tparam Executor OpenMPExecutor, SerialExecutor, or CudaExecutor.
 *
 * Both backends count and fill the same full directed row ranges. Each row stores
 * every source/image candidate within cutoff + skin, so evaluation does not
 * rescan the translation table. Construction is currently O(N^2) in particles
 * and candidate translations. Self images are retained; the real-space loop
 * removes only the zero-displacement self term.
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
    using Memory     = detail::ExecutionMemory<Executor>;
    using Algorithms = detail::ExecutionAlgorithms<Executor>;
    template <class T>
    using Buffer = typename Memory::template Buffer<T>;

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
        // Bound both worst-case row storage and component storage before allocation.
        if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()) - 1 ||
            (count != 0 && count > std::numeric_limits<std::size_t>::max() / count))
            throw std::length_error("Verlet neighbor-list particle count exceeds supported size");

        Algorithms::synchronize(executor);
        auto translations =
            Memory::upload(real_space_lattice_translations(cell, candidate_cutoff), executor);
        auto borrowed  = detail::borrow_field(positions);
        auto reference = Memory::template allocate<Real>(count * 3, executor);
        auto counts    = Memory::template allocate<std::size_t>(count, executor);
        auto offsets   = Memory::template allocate<std::size_t>(count + 1, executor);
        Algorithms::for_each(count,
                             detail::CopyReferencePosition<Real, decltype(borrowed)>{
                                 borrowed, TensorFieldView<Real, 3>(reference.data(), count)},
                             executor);
        Algorithms::for_each(count,
                             detail::BuildVerletRow<false, Real, decltype(borrowed)>{
                                 cell,
                                 borrowed,
                                 translations.data(),
                                 translations.size(),
                                 candidate_cutoff * candidate_cutoff,
                                 counts.data(),
                                 nullptr,
                                 nullptr},
                             executor);
        const auto index_count = Algorithms::scan(counts, offsets, executor);
        auto       images      = Memory::template allocate<NeighborImage>(index_count, executor);
        Algorithms::for_each(count,
                             detail::BuildVerletRow<true, Real, decltype(borrowed)>{
                                 cell,
                                 borrowed,
                                 translations.data(),
                                 translations.size(),
                                 candidate_cutoff * candidate_cutoff,
                                 nullptr,
                                 offsets.data(),
                                 images.data()},
                             executor);
        typename Algorithms::MovementCheck movement(count, executor);
        Algorithms::synchronize(executor);
        // Commit only after all preparation succeeds; old views are now invalidated.
        reference_    = std::move(reference);
        offsets_      = std::move(offsets);
        images_       = std::move(images);
        translations_ = std::move(translations);
        movement_     = std::move(movement);
        cell_         = cell;
        cutoff_       = cutoff;
        skin_         = skin;
        count_        = count;
    }

    /** @brief Check cell, count, cutoff, and maximum displacement against half the skin.
     * Periodically wrapped coordinates are supported. Conservatively reports a
     * rebuild for movements larger than half the skin. Cached images stay anchored
     * to the build positions even when a pair crosses a centered-cell boundary.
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
        Memory::validate(reference_, executor);
        auto borrowed = detail::borrow_field(positions);
        Algorithms::for_each(count_,
                             detail::CheckVerletMovement<Real, decltype(borrowed)>{
                                 cell,
                                 borrowed,
                                 TensorFieldView<const Real, 3>(reference_.data(), count_),
                                 Real{0.25} * skin_ * skin_,
                                 movement_->flags.data()},
                             executor);
        return Algorithms::any_flag(*movement_, executor);
    }

    /// @brief Borrow image-aware rows in the executor's memory space; invalidated by rebuild.
    [[nodiscard]] ExternalNeighborList view() const noexcept
    {
        static_assert(sizeof(NeighborImage) == 2 * sizeof(std::size_t));
        const auto*    image               = images_.data();
        const auto*    source_indices      = image ? &image->source : nullptr;
        const auto*    translation_indices = image ? &image->translation : nullptr;
        constexpr auto translation_stride =
            static_cast<std::ptrdiff_t>(sizeof(NeighborImage) / sizeof(std::size_t));
        return {offsets_.data(),
                1,
                source_indices,
                translation_stride,
                translation_indices,
                translation_stride,
                count_,
                translations_.data(),
                translations_.size(),
                sizeof(Real),
                reference_.data()};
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
    /// @brief Borrow the candidate translation table in executor-accessible storage.
    [[nodiscard]] const void* translations() const noexcept { return translations_.data(); }
    /// @brief Packed reference positions anchoring the cached periodic image indices.
    [[nodiscard]] const void* reference_positions() const noexcept { return reference_.data(); }
    /// @brief Return the number of candidate translations.
    [[nodiscard]] std::size_t translation_count() const noexcept { return translations_.size(); }
    /// @brief Return the scalar size of entries in the translation table.
    [[nodiscard]] constexpr std::size_t translation_scalar_size() const noexcept
    {
        return sizeof(Real);
    }

   private:
    std::optional<PeriodicCell<Real>>                         cell_;
    Buffer<Real>                                              reference_;
    Buffer<std::size_t>                                       offsets_;
    Buffer<NeighborImage>                                     images_;
    Buffer<Tensor<Real, 3>>                                   translations_;
    mutable std::optional<typename Algorithms::MovementCheck> movement_;
    Real                                                      cutoff_ = Real{0}, skin_ = Real{0};
    std::size_t                                               count_ = 0;
};

static_assert(RealSpaceNeighborList<AllPairsNeighborList>);
static_assert(RealSpaceNeighborList<ExternalNeighborList>);
static_assert(RealSpaceNeighborList<VerletNeighborList<>>);
}  // namespace libewald
