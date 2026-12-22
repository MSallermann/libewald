#pragma once

/**
 * @file ewald/mesh/grid.hpp
 * @brief Backend-independent descriptions of uniform three-dimensional grids.
 */

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace libewald::mesh
{
/** @brief Number of mesh points along each fractional cell axis. */
struct GridShape
{
    std::size_t x;  ///< Points along the first lattice vector.
    std::size_t y;  ///< Points along the second lattice vector.
    std::size_t z;  ///< Points along the third lattice vector.

    /**
     * @brief Return the total number of grid points.
     * @throws std::invalid_argument If an extent is zero.
     * @throws std::length_error If the product cannot be represented by ``size_t``.
     */
    [[nodiscard]] std::size_t point_count() const
    {
        if (x == 0 || y == 0 || z == 0)
        {
            throw std::invalid_argument("Grid extents must be positive");
        }
        if (x > std::numeric_limits<std::size_t>::max() / y ||
            x * y > std::numeric_limits<std::size_t>::max() / z)
        {
            throw std::length_error("Grid size exceeds size_t");
        }
        return x * y * z;
    }

    /// @brief Compare all three grid extents.
    [[nodiscard]] bool operator==(const GridShape&) const noexcept = default;
};

}  // namespace libewald::mesh
// Preserve the established application-facing names.
namespace libewald
{
using mesh::GridShape;
}  // namespace libewald
