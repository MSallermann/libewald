#pragma once

/** @file ewald/evaluation/config.hpp
 * @brief Configuration records used by the prepared Ewald workflow.
 */

#include <concepts>
#include <libewald/ewald/mesh/grid.hpp>

namespace libewald
{
/** @brief Select direct Ewald without linking an FFT implementation. */
struct NoFft
{
};

/** @brief Where declared PME differential operators are evaluated. */
enum class MeshDifferentiation
{
    spectral,     ///< Multiply Fourier channels by powers of i*k (the default).
    mesh_weights  ///< Differentiate particle assignment and interpolation weights.
};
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
    GridShape grid;  ///< Mesh resolution in fractional coordinates.
    /// Real and reciprocal cutoffs, in the same order as direct Ewald.
    EwaldCutoffs<Real>  cutoffs;
    MeshDifferentiation differentiation = MeshDifferentiation::spectral;

    /// @brief Require an explicit cutoff record; the former three-number form is rejected.
    ParticleMeshParameters(GridShape           mesh,
                           EwaldCutoffs<Real>  limits,
                           MeshDifferentiation method = MeshDifferentiation::spectral)
        : grid(mesh), cutoffs(limits), differentiation(method)
    {
    }
};
}  // namespace libewald
