#pragma once

/**
 * @file ewald/direct/plan.hpp
 * @brief Prepared geometry and reciprocal vectors for repeated Ewald sums.
 */

#include <cmath>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/lattice_vectors.hpp>
#include <libewald/core/periodic_cell.hpp>
#include <libewald/detail/execution_storage.hpp>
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
 * @tparam Executor Selects host or device storage; no executor instance is retained.
 *
 * Constructing a plan validates the cutoffs and generates the reciprocal
 * vectors and real-space lattice translations once. Reuse the plan while the
 * kernel parameters and cutoffs remain unchanged; call ``update_cell`` when
 * the simulation cell changes.
 */
template <EwaldKernel Kernel, SumExecutionPolicy Executor = OpenMPExecutor>
class EwaldPlan
{
    using Backend      = detail::ExecutionStorage<Executor>;
    using VectorBuffer = typename Backend::template Buffer<typename Kernel::coordinate_type>;

   public:
    /// @brief Scalar precision selected by the kernel.
    using scalar_type = detail::kernel_scalar_t<Kernel>;
    /// @brief Geometry in the kernel precision.
    using cell_type = PeriodicCell<scalar_type>;
    /** @brief Prepare lattice vectors in the executor's accessible memory.
     * @param cell Periodic simulation geometry.
     * @param kernel Analytical interaction kernel, owned by value.
     * @param cutoffs Real- and reciprocal-space truncation radii.
     * @param executor Execution context for preparation; not retained.
     */
    EwaldPlan(cell_type                 cell,
              Kernel                    kernel,
              EwaldCutoffs<scalar_type> cutoffs,
              const Executor&           executor)
        : cell_(cell),
          kernel_(std::move(kernel)),
          real_space_cutoff_(cutoffs.real_space),
          reciprocal_space_cutoff_(cutoffs.reciprocal_space)
    {
        update_cell(cell, executor);
    }

    /**
     * @brief Replace the periodic cell and rebuild cell-dependent data.
     * @param cell New periodic simulation cell.
     * @param executor Execution context; finish outstanding uses on other streams first.
     *
     * The kernel, cutoffs, and plan object remain unchanged. Reciprocal vectors
     * and real-space translation candidates are regenerated for the new cell.
     * Call workspace.prepare(reciprocal_vectors().size(), executor) afterward
     * to ensure the workspace fits any increase in reciprocal-vector count.
     */
    void update_cell(cell_type cell, const Executor& executor)
    {
        validate(executor);
        auto reciprocal   = reciprocal_space_vectors(cell, reciprocal_space_cutoff_);
        auto translations = real_space_lattice_translations(cell, real_space_cutoff_);
        executor.synchronize();
        auto new_reciprocal      = Backend::upload(std::move(reciprocal), executor);
        auto new_translations    = Backend::upload(std::move(translations), executor);
        reciprocal_vectors_      = std::move(new_reciprocal);
        real_space_translations_ = std::move(new_translations);
        cell_                    = std::move(cell);
    }

    /// @brief Verify that this executor can access the plan's geometry buffers.
    void validate(const Executor& executor) const
    {
        Backend::validate(reciprocal_vectors_, executor);
        Backend::validate(real_space_translations_, executor);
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
    /// @brief Borrow reciprocal vectors in executor-accessible memory (device memory for CUDA).
    [[nodiscard]] const VectorBuffer& reciprocal_vectors() const noexcept
    {
        return reciprocal_vectors_;
    }
    /// @brief Borrow candidate translations in executor-accessible memory.
    [[nodiscard]] const VectorBuffer& real_space_translations() const noexcept
    {
        return real_space_translations_;
    }

   private:
    cell_type    cell_;
    Kernel       kernel_;
    scalar_type  real_space_cutoff_;
    scalar_type  reciprocal_space_cutoff_;
    VectorBuffer reciprocal_vectors_;
    VectorBuffer real_space_translations_;
};

}  // namespace libewald
