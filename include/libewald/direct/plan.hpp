#pragma once

/**
 * @file plan.hpp
 * @brief Immutable geometry and reciprocal vectors for repeated Ewald sums.
 */

#include <cmath>
#include <cstddef>
#include <libewald/kernel.hpp>
#include <libewald/lattice_vectors.hpp>
#include <libewald/periodic_cell.hpp>
#include <utility>
#include <vector>

namespace libewald
{
/**
 * @brief Real- and reciprocal-space truncation radii for an Ewald sum.
 *
 * Use named C++20 aggregate initialization so that the two cutoffs cannot be
 * confused at a call site:
 *
 * @code{.cpp}
 * libewald::EwaldCutoffs cutoffs{
 *     .real_space = 6.0,
 *     .reciprocal_space = 8.0,
 * };
 * @endcode
 */
template <std::floating_point Real = double>
struct EwaldCutoffs
{
    Real real_space;        ///< Real-space cutoff in length units.
    Real reciprocal_space;  ///< Reciprocal-space cutoff in inverse-length units.
};

/**
 * @brief Prepared data shared by repeated Ewald evaluations.
 * @tparam Kernel Analytical Ewald kernel type.
 *
 * Constructing a plan validates the cutoffs and generates the reciprocal
 * vectors and real-space lattice translations once. Reuse the plan while the
 * kernel parameters and cutoffs remain unchanged; call ``update_cell`` when
 * the simulation cell changes.
 */
template <EwaldKernel Kernel>
class EwaldPlan
{
   public:
    /// @brief Scalar precision selected by the kernel.
    using scalar_type = detail::kernel_scalar_t<Kernel>;
    /// @brief Geometry in the kernel precision.
    using cell_type = PeriodicCell<scalar_type>;
    /// @brief Construct a plan and precompute its lattice-vector data.
    EwaldPlan(cell_type cell, Kernel kernel, EwaldCutoffs<scalar_type> cutoffs)
        : cell_(cell),
          kernel_(std::move(kernel)),
          real_space_cutoff_(cutoffs.real_space),
          reciprocal_space_cutoff_(cutoffs.reciprocal_space),
          reciprocal_vectors_(reciprocal_space_vectors(cell_, reciprocal_space_cutoff_)),
          real_space_translations_(real_space_lattice_translations(cell_, real_space_cutoff_))
    {
    }

    /**
     * @brief Replace the periodic cell and rebuild cell-dependent data.
     * @param cell New periodic simulation cell.
     *
     * The kernel, cutoffs, and plan object remain unchanged. Reciprocal vectors
     * and real-space translation candidates are regenerated for the new cell.
     * Call workspace.prepare(reciprocal_vectors().size(), executor) afterward
     * to ensure the workspace fits any increase in reciprocal-vector count.
     */
    void update_cell(cell_type cell)
    {
        auto reciprocal_vectors      = reciprocal_space_vectors(cell, reciprocal_space_cutoff_);
        auto real_space_translations = real_space_lattice_translations(cell, real_space_cutoff_);
        cell_                        = std::move(cell);
        reciprocal_vectors_          = std::move(reciprocal_vectors);
        real_space_translations_     = std::move(real_space_translations);
    }

    /// @brief Return the periodic cell.
    [[nodiscard]] const cell_type& cell() const noexcept { return cell_; }
    /// @brief Return the analytical kernel.
    [[nodiscard]] const Kernel& kernel() const noexcept { return kernel_; }
    /// @brief Return the real-space cutoff.
    [[nodiscard]] scalar_type real_space_cutoff() const noexcept { return real_space_cutoff_; }
    /// @brief Return the reciprocal-space cutoff.
    [[nodiscard]] scalar_type reciprocal_space_cutoff() const noexcept
    {
        return reciprocal_space_cutoff_;
    }
    /// @brief Return the precomputed nonzero reciprocal vectors.
    [[nodiscard]] const std::vector<typename cell_type::vector_type>& reciprocal_vectors()
        const noexcept
    {
        return reciprocal_vectors_;
    }
    /// @brief Return the precomputed candidate real-space lattice translations.
    [[nodiscard]] const std::vector<typename cell_type::vector_type>& real_space_translations()
        const noexcept
    {
        return real_space_translations_;
    }

   private:
    cell_type                                    cell_;
    Kernel                                       kernel_;
    scalar_type                                  real_space_cutoff_;
    scalar_type                                  reciprocal_space_cutoff_;
    std::vector<typename cell_type::vector_type> reciprocal_vectors_;
    std::vector<typename cell_type::vector_type> real_space_translations_;
};

}  // namespace libewald
