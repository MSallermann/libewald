#pragma once

/**
 * @file ewald_plan.hpp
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
struct EwaldCutoffs
{
    double real_space;        ///< Real-space cutoff in length units.
    double reciprocal_space;  ///< Reciprocal-space cutoff in inverse-length units.
};

/**
 * @brief Immutable data shared by repeated Ewald evaluations.
 * @tparam Kernel Analytical Ewald kernel type.
 *
 * Constructing a plan validates the cutoffs and generates the reciprocal
 * vectors once. Reuse the plan while the cell, kernel parameters, and cutoffs
 * remain unchanged.
 */
template <EwaldKernel Kernel>
class EwaldPlan
{
   public:
    /// @brief Construct a plan and precompute its reciprocal vectors.
    EwaldPlan(PeriodicCell cell, Kernel kernel, EwaldCutoffs cutoffs)
        : cell_(cell),
          kernel_(std::move(kernel)),
          real_space_cutoff_(cutoffs.real_space),
          reciprocal_space_cutoff_(cutoffs.reciprocal_space),
          reciprocal_vectors_(reciprocal_space_vectors(cell_, reciprocal_space_cutoff_))
    {
        detail::validate_cutoff(real_space_cutoff_);
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            const auto&  inverse = cell_.inverse_lattice();
            const double dual_norm =
                std::hypot(inverse(axis, 0), inverse(axis, 1), inverse(axis, 2));
            const double maximum_index = 0.5 + real_space_cutoff_ * dual_norm;
            // A centered fractional displacement lies in [-1/2, 1/2), so
            // these extreme bounds cover every pair evaluated in parallel.
            static_cast<void>(detail::checked_ceil(maximum_index));
            static_cast<void>(detail::checked_floor(-maximum_index));
        }
    }

    /// @brief Return the periodic cell.
    [[nodiscard]] const PeriodicCell& cell() const noexcept { return cell_; }
    /// @brief Return the analytical kernel.
    [[nodiscard]] const Kernel& kernel() const noexcept { return kernel_; }
    /// @brief Return the real-space cutoff.
    [[nodiscard]] double real_space_cutoff() const noexcept { return real_space_cutoff_; }
    /// @brief Return the reciprocal-space cutoff.
    [[nodiscard]] double reciprocal_space_cutoff() const noexcept
    {
        return reciprocal_space_cutoff_;
    }
    /// @brief Return the precomputed nonzero reciprocal vectors.
    [[nodiscard]] const std::vector<PeriodicCell::vector_type>& reciprocal_vectors() const noexcept
    {
        return reciprocal_vectors_;
    }

   private:
    PeriodicCell                           cell_;
    Kernel                                 kernel_;
    double                                 real_space_cutoff_;
    double                                 reciprocal_space_cutoff_;
    std::vector<PeriodicCell::vector_type> reciprocal_vectors_;
};

}  // namespace libewald
