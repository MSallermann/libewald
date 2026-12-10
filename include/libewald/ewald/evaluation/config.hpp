#pragma once

/** @file ewald/evaluation/config.hpp
 * @brief Configuration records used by the prepared Ewald workflow.
 */

#include <concepts>
#include <libewald/ewald/mesh/grid.hpp>

namespace libewald
{
/** @brief Real- and reciprocal-space cutoffs for direct Ewald evaluation. */
template <std::floating_point Real = double>
struct EwaldCutoffs
{
    Real real_space;        ///< Real-space truncation radius.
    Real reciprocal_space;  ///< Reciprocal-space truncation radius.
};

/** @brief Mesh and cutoff parameters for prepared PME evaluation. */
template <std::floating_point Real = double>
struct ParticleMeshParameters
{
    GridShape grid;                     ///< Mesh resolution in fractional coordinates.
    Real      reciprocal_space_cutoff;  ///< Spherical cutoff applied to FFT modes.
    Real      real_space_cutoff;        ///< Real-space truncation radius.
};
}  // namespace libewald
