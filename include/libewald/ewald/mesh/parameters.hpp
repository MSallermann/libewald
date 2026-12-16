#pragma once

/** @file ewald/mesh/parameters.hpp
 * @brief Mesh sizing and reciprocal-mode preparation for the prepared PME path.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <libewald/core/lattice_vectors.hpp>
#include <libewald/core/periodic_cell.hpp>
#include <libewald/ewald/mesh/grid.hpp>
#include <libewald/ewald/mesh/interpolation.hpp>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace libewald
{
/**
 * @brief Return the smallest Nyquist-safe mesh for a reciprocal cutoff.
 * @param cell Periodic simulation cell.
 * @param reciprocal_space_cutoff Positive reciprocal-space cutoff.
 * @return Mesh extents that can represent every retained reciprocal mode
 *         without aliasing.
 * @throws std::invalid_argument If the cutoff is not positive and finite.
 * @throws std::length_error If a required mesh extent cannot be represented.
 */
template <std::floating_point Real>
[[nodiscard]] inline GridShape minimum_particle_mesh_grid(
    const PeriodicCell<Real>& cell, std::type_identity_t<Real> reciprocal_space_cutoff)
{
    detail::validate_cutoff(reciprocal_space_cutoff);
    GridShape result{};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const auto& lattice = cell.lattice();
        const Real  lattice_vector_norm =
            std::hypot(lattice(0, axis), lattice(1, axis), lattice(2, axis));
        const auto required_frequency = detail::checked_floor(
            lattice_vector_norm * reciprocal_space_cutoff / (Real{2} * std::numbers::pi_v<Real>));
        const auto maximum_extent = std::numeric_limits<std::size_t>::max();
        if (required_frequency < 0 || static_cast<std::uintmax_t>(required_frequency) >
                                          (static_cast<std::uintmax_t>(maximum_extent) - 1U) / 2U)
            throw std::length_error("Required FFT grid extent exceeds size_t");
        const std::size_t extent         = 2U * static_cast<std::size_t>(required_frequency) + 1U;
        const std::size_t minimum_extent = 2U;
        if (axis == 0)
            result.x = std::max(extent, minimum_extent);
        else if (axis == 1)
            result.y = std::max(extent, minimum_extent);
        else
            result.z = std::max(extent, minimum_extent);
    }
    return result;
}

namespace detail
{
template <std::floating_point Real>
inline void validate_grid_covers_cutoff(const PeriodicCell<Real>&  cell,
                                        const GridShape&           shape,
                                        std::type_identity_t<Real> cutoff)
{
    const auto minimum_grid = minimum_particle_mesh_grid(cell, cutoff);
    for (std::size_t axis = 0; axis < 3; ++axis)
        if (grid_extent(shape, axis) < grid_extent(minimum_grid, axis))
            throw std::invalid_argument("FFT grid is too small for the reciprocal cutoff");
}

/** Visit active reciprocal modes once during prepared PME construction. */
template <class Real, class Interpolation, class Visitor>
std::vector<Real> prepare_mesh_modes(const PeriodicCell<Real>& cell,
                                     GridShape                 grid,
                                     Real                      cutoff,
                                     const Interpolation&      interpolation,
                                     Visitor                   visitor)
{
    validate_grid_covers_cutoff(cell, grid, cutoff);
    const Real        cutoff_squared = cutoff * cutoff;
    std::vector<Real> corrections(grid.point_count(), Real{0});
    for (std::size_t x = 0; x < grid.x; ++x)
        for (std::size_t y = 0; y < grid.y; ++y)
            for (std::size_t z = 0; z < grid.z; ++z)
            {
                const auto f = grid_frequency(grid, x, y, z);
                if (f.x == 0 && f.y == 0 && f.z == 0) continue;
                const auto k = integer_combination(cell.reciprocal_lattice(), f.x, f.y, f.z);
                if (squared_norm(k) > cutoff_squared) continue;
                const auto window     = interpolation.fourier_window(f, grid);
                const Real correction = Real{1} / (window * window);
                if (!std::isfinite(window) || !std::isfinite(correction) || correction <= Real{0})
                    throw std::invalid_argument(
                        "Mesh interpolation window is not invertible at an active mode");
                corrections[grid_offset(grid, x, y, z)] = correction;
                visitor(grid_offset(grid, x, y, z), k);
            }
    return corrections;
}
}  // namespace detail
}  // namespace libewald
