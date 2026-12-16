#pragma once

/** @file ewald/evaluation/config.hpp
 * @brief Configuration records used by the prepared Ewald workflow.
 */

#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/core/boundary.hpp>
#include <libewald/core/periodic_cell.hpp>
#include <libewald/ewald/mesh/grid.hpp>
#include <stdexcept>

namespace libewald
{
/** @brief User-selected boundary condition for a prepared plan. */
template <std::floating_point Real = double>
struct BoundaryParameters
{
    BoundaryCondition condition = BoundaryCondition::periodic3d;
    /**
     * Optional physical slab normal. A zero vector derives the normal from
     * the first two cell vectors, which is the conventional triclinic slab
     * layout. The vector is normalized during preparation.
     */
    Tensor<Real, 3> normal{};
};

namespace detail
{
template <std::floating_point Real>
[[nodiscard]] inline Tensor<Real, 3> boundary_cross(const Tensor<Real, 3>& a,
                                                    const Tensor<Real, 3>& b) noexcept
{
    Tensor<Real, 3> result;
    result(0) = a(1) * b(2) - a(2) * b(1);
    result(1) = a(2) * b(0) - a(0) * b(2);
    result(2) = a(0) * b(1) - a(1) * b(0);
    return result;
}

template <std::floating_point Real>
[[nodiscard]] inline Real boundary_dot(const Tensor<Real, 3>& a, const Tensor<Real, 3>& b) noexcept
{
    return a(0) * b(0) + a(1) * b(1) + a(2) * b(2);
}

template <std::floating_point Real>
[[nodiscard]] inline BoundaryGeometry<Real> prepare_boundary_geometry(
    const PeriodicCell<Real>& cell, const BoundaryParameters<Real>& parameters)
{
    BoundaryGeometry<Real> result;
    result.condition = parameters.condition;
    result.volume    = cell.volume();
    if (parameters.condition == BoundaryCondition::periodic3d) return result;

    const auto&     lattice = cell.lattice();
    Tensor<Real, 3> first, second;
    for (std::size_t component = 0; component < 3; ++component)
    {
        first(component)  = lattice(component, 0);
        second(component) = lattice(component, 1);
    }
    const auto plane_normal = boundary_cross(first, second);
    const Real plane_area   = std::sqrt(boundary_dot(plane_normal, plane_normal));
    if (!(plane_area > Real{0}) || !std::isfinite(plane_area))
        throw std::invalid_argument("Slab periodic-plane vectors must be independent");

    auto       normal      = parameters.normal;
    const Real normal_norm = std::sqrt(boundary_dot(normal, normal));
    if (normal_norm == Real{0})
        normal = plane_normal;
    else if (!std::isfinite(normal_norm) || normal_norm <= Real{0})
        throw std::invalid_argument("Slab normal must be finite and nonzero");

    const Real selected_norm = std::sqrt(boundary_dot(normal, normal));
    if (!std::isfinite(selected_norm) || selected_norm <= Real{0})
        throw std::invalid_argument("Slab normal must be finite and nonzero");
    for (std::size_t component = 0; component < 3; ++component)
        result.normal(component) = normal(component) / selected_norm;
    result.area = plane_area;
    return result;
}
}  // namespace detail

/** @brief Real- and reciprocal-space cutoffs for direct Ewald evaluation. */
template <std::floating_point Real = double>
struct EwaldCutoffs
{
    Real                     real_space;        ///< Real-space truncation radius.
    Real                     reciprocal_space;  ///< Reciprocal-space truncation radius.
    BoundaryParameters<Real> boundary{};        ///< Boundary convention.
};

/** @brief Mesh and cutoff parameters for prepared PME evaluation. */
template <std::floating_point Real = double>
struct ParticleMeshParameters
{
    GridShape                grid;  ///< Mesh resolution in fractional coordinates.
    Real                     reciprocal_space_cutoff;  ///< Spherical cutoff applied to FFT modes.
    Real                     real_space_cutoff;        ///< Real-space truncation radius.
    BoundaryParameters<Real> boundary{};               ///< Boundary convention.
};
}  // namespace libewald
