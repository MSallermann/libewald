#pragma once

/**
 * @file neighbor_list.hpp
 * @brief Pluggable real-space neighbor-list providers.
 */

#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/execution.hpp>
#include <libewald/lattice_vectors.hpp>
#include <libewald/tensor_field.hpp>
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

/**
 * @brief Candidate provider that visits every source for every target.
 *
 * This is the provider used by the existing all-pairs real-space path. It is
 * allocation-free and useful as a reference implementation or for small
 * systems.
 */
class AllPairsNeighborList
{
   public:
    /** @brief Construct an all-pairs provider for ``particle_count`` particles. */
    explicit AllPairsNeighborList(std::size_t particle_count) noexcept
        : particle_count_(particle_count)
    {
    }

    /// @brief Return the number of target and source particles represented.
    [[nodiscard]] std::size_t particle_count() const noexcept { return particle_count_; }

    /// @brief Return every source index for one target.
    [[nodiscard]] auto neighbors(std::size_t target) const noexcept
    {
        assert(target < particle_count_);
        return std::views::iota(std::size_t{0}, particle_count_);
    }

   private:
    std::size_t particle_count_;
};

/**
 * @brief Reusable Verlet candidate list for periodic real-space sums.
 *
 * The list is built with an enlarged radius ``cutoff + skin``. While every
 * particle moves by less than ``skin / 2`` from its reference position, the
 * candidate list remains valid. The evaluator still applies the requested
 * exact cutoff, so the skin only changes when the list must be rebuilt.
 *
 * The list stores source-particle indices only. Periodic images remain under
 * control of the real-space evaluator, which keeps the list valid when a
 * wrapped particle crosses a cell boundary.
 */
template <std::floating_point Real = double>
class VerletNeighborList
{
   public:
    /// @brief Construct an empty list that must be prepared before use.
    VerletNeighborList() = default;

    /**
     * @brief Build the list with a caller-provided execution policy.
     * @tparam PositionField Owning field or view of three-component positions.
     * @tparam Executor Serial or parallel indexed-loop executor.
     * @param cell Periodic simulation cell.
     * @param positions Cartesian particle positions.
     * @param cutoff Exact real-space cutoff used during evaluation.
     * @param skin Additional candidate-list radius; must be finite and nonnegative.
     * @param executor Executor used to build independent target-particle rows.
     *
     * Candidate counting and CSR index filling run in parallel. The prefix sum
     * that converts row counts into offsets is serial and linear in the number
     * of particles.
     */
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    template <class PositionField, ExecutionPolicy Executor>
    void rebuild(const PeriodicCell<Real>& cell,
                 const PositionField&      positions,
                 Real                      cutoff,
                 Real                      skin,
                 const Executor&           executor)
    {
        detail::validate_cutoff(cutoff);
        if (!(skin >= Real{0}) || !std::isfinite(skin))
        {
            throw std::invalid_argument("Verlet neighbor-list skin must be finite and nonnegative");
        }
        if (positions.size() > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()))
        {
            throw std::length_error("Verlet neighbor-list particle count exceeds ptrdiff_t");
        }

        const Real candidate_cutoff = cutoff + skin;
        detail::validate_cutoff(candidate_cutoff);
        const auto translations = real_space_lattice_translations(cell, candidate_cutoff);

        TensorField<Real, 3> reference_positions(positions.size());
        executor.for_each(positions.size(),
                          [&](std::size_t particle, std::size_t)
                          {
                              for (std::size_t axis = 0; axis < 3; ++axis)
                              {
                                  reference_positions(particle, axis) = positions[particle](axis);
                              }
                          });

        std::vector<std::size_t> counts(positions.size(), 0);
        executor.for_each(
            positions.size(),
            [&](std::size_t target, std::size_t)
            {
                for (std::size_t source = 0; source < positions.size(); ++source)
                {
                    typename PeriodicCell<Real>::vector_type displacement;
                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        displacement(axis) = positions[target](axis) - positions[source](axis);
                    }

                    bool within_skin = false;
                    for_each_cached_real_space_vector(cell,
                                                      displacement,
                                                      translations,
                                                      candidate_cutoff,
                                                      [&](const auto&) { within_skin = true; });
                    if (within_skin)
                    {
                        ++counts[target];
                    }
                }
            });

        std::vector<std::size_t> offsets(positions.size() + 1, 0);
        for (std::size_t target = 0; target < positions.size(); ++target)
        {
            offsets[target + 1] = offsets[target] + counts[target];
        }

        std::vector<std::size_t> indices(offsets.back());
        executor.for_each(
            positions.size(),
            [&](std::size_t target, std::size_t)
            {
                std::size_t output = offsets[target];
                for (std::size_t source = 0; source < positions.size(); ++source)
                {
                    typename PeriodicCell<Real>::vector_type displacement;
                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        displacement(axis) = positions[target](axis) - positions[source](axis);
                    }

                    bool within_skin = false;
                    for_each_cached_real_space_vector(cell,
                                                      displacement,
                                                      translations,
                                                      candidate_cutoff,
                                                      [&](const auto&) { within_skin = true; });
                    if (within_skin)
                    {
                        indices[output++] = source;
                    }
                }
            });

        cell_                = cell;
        reference_positions_ = std::move(reference_positions);
        offsets_             = std::move(offsets);
        indices_             = std::move(indices);
        cutoff_              = cutoff;
        skin_                = skin;
        prepared_            = true;
    }

    /**
     * @brief Return whether the list must be rebuilt before an evaluation.
     *
     * A changed lattice, cutoff, particle count, or displacement greater than
     * half the skin invalidates the list. The displacement check uses the
     * current cell's minimum-image displacement, so wrapped coordinates remain
     * usable across periodic boundaries.
     */
    template <class PositionField>
    [[nodiscard]] bool needs_rebuild(const PeriodicCell<Real>& cell,
                                     const PositionField&      positions,
                                     Real                      cutoff) const
    {
        if (!prepared_ || positions.size() != particle_count() || cutoff != cutoff_ ||
            !same_lattice(cell, *cell_))
        {
            return true;
        }

        const Real displacement_limit = Real{0.5} * skin_;
        for (std::size_t particle = 0; particle < positions.size(); ++particle)
        {
            typename PeriodicCell<Real>::vector_type displacement;
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                displacement(axis) =
                    positions[particle](axis) - reference_positions_(particle, axis);
            }
            if (detail::vector_norm(detail::centered_displacement(cell, displacement)) >
                displacement_limit)
            {
                return true;
            }
        }
        return false;
    }

    /// @brief Return the number of target and source particles represented.
    [[nodiscard]] std::size_t particle_count() const noexcept
    {
        return offsets_.empty() ? 0 : offsets_.size() - 1;
    }

    /// @brief Return the configured skin distance.
    [[nodiscard]] Real skin() const noexcept { return skin_; }

    /// @brief Return source candidates for one target particle.
    [[nodiscard]] std::span<const std::size_t> neighbors(std::size_t target) const noexcept
    {
        assert(target < particle_count());
        return {indices_.data() + offsets_[target], offsets_[target + 1] - offsets_[target]};
    }

   private:
    [[nodiscard]] static bool same_lattice(const PeriodicCell<Real>& lhs,
                                           const PeriodicCell<Real>& rhs) noexcept
    {
        for (std::size_t component = 0; component < PeriodicCell<Real>::matrix_type::size;
             ++component)
        {
            if (lhs.lattice().data()[component] != rhs.lattice().data()[component])
            {
                return false;
            }
        }
        return true;
    }

    std::optional<PeriodicCell<Real>> cell_;
    TensorField<Real, 3>              reference_positions_;
    std::vector<std::size_t>          offsets_;
    std::vector<std::size_t>          indices_;
    Real                              cutoff_   = Real{0};
    Real                              skin_     = Real{0};
    bool                              prepared_ = false;
};

}  // namespace libewald
