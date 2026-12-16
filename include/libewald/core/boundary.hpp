#pragma once

/**
 * @file core/boundary.hpp
 * @brief Boundary-condition geometry passed to kernel boundary hooks.
 */

#include <concepts>
#include <cstdint>
#include <libewald/core/tensor.hpp>

namespace libewald
{
/** @brief Boundary convention selected for a prepared Ewald evaluation. */
enum class BoundaryCondition : std::uint8_t
{
    periodic3d,  ///< Fully periodic three-dimensional Ewald sum.
    slab         ///< Three-dimensional vacuum/slab correction convention.
};

/**
 * @brief Cell-dependent geometry made available to a kernel boundary hook.
 *
 * ``normal`` is the physical slab normal.  ``area`` is the area of the
 * periodic plane and ``volume`` is the volume of the underlying 3D cell.
 * The values are prepared from the cell and are therefore suitable for
 * capture by host and device evaluation tasks.
 */
template <std::floating_point Real = double>
struct BoundaryGeometry
{
    BoundaryCondition condition = BoundaryCondition::periodic3d;
    Tensor<Real, 3>   normal{};
    Real              area   = Real{0};
    Real              volume = Real{0};
};
}  // namespace libewald
