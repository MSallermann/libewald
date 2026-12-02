#pragma once

/**
 * @file ewald_workspace.hpp
 * @brief Caller-owned reusable scratch storage for Ewald sums.
 */

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <libewald/kernel.hpp>
#include <libewald/tensor_field.hpp>
#include <limits>
#include <stdexcept>

namespace libewald
{
/**
 * @brief Reusable per-worker scratch storage for an Ewald kernel.
 * @tparam Kernel Analytical Ewald kernel type.
 *
 * Call ``prepare`` outside a performance-sensitive evaluation. An evaluation
 * whose particle and worker counts fit the prepared capacities performs no
 * workspace allocation. Use a separate workspace for each concurrent call.
 */
template <EwaldKernel Kernel>
class EwaldWorkspace
{
   public:
    /// Tensor type accumulated for each particle and worker.
    using result_type = typename Kernel::result_type;

    /// @brief Construct an empty workspace.
    EwaldWorkspace() = default;

    /** @brief Construct storage for the supplied particle and worker capacities. */
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    EwaldWorkspace(std::size_t particle_capacity, std::size_t worker_capacity)
    {
        prepare(particle_capacity, worker_capacity);
    }

    /**
     * @brief Enlarge the workspace if either requested capacity has grown.
     * @throws std::length_error If the combined field size overflows ``size_t``.
     */
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    void prepare(std::size_t particle_capacity, std::size_t worker_capacity)
    {
        if (worker_capacity == 0)
        {
            throw std::invalid_argument("Ewald workspace requires at least one worker");
        }
        const std::size_t new_particle_capacity = std::max(particle_capacity_, particle_capacity);
        const std::size_t new_worker_capacity   = std::max(worker_capacity_, worker_capacity);
        if (new_particle_capacity != 0 &&
            new_worker_capacity > std::numeric_limits<std::size_t>::max() / new_particle_capacity)
        {
            throw std::length_error("Ewald workspace size exceeds size_t");
        }
        partial_results_.resize(new_particle_capacity * new_worker_capacity);
        particle_capacity_ = new_particle_capacity;
        worker_capacity_   = new_worker_capacity;
    }

    /// @brief Return whether an evaluation fits without enlarging the workspace.
    [[nodiscard]] bool supports(std::size_t particle_count, std::size_t worker_count) const noexcept
    {
        return particle_count <= particle_capacity_ && worker_count <= worker_capacity_;
    }

    /// @brief Return the prepared particle capacity per worker.
    [[nodiscard]] std::size_t particle_capacity() const noexcept { return particle_capacity_; }
    /// @brief Return the prepared worker capacity.
    [[nodiscard]] std::size_t worker_capacity() const noexcept { return worker_capacity_; }

    /// @brief Borrow one worker's partial result for one particle.
    [[nodiscard]] auto partial_result(std::size_t worker, std::size_t particle) noexcept
    {
        assert(worker < worker_capacity_);
        assert(particle < particle_capacity_);
        return partial_results_[worker * particle_capacity_ + particle];
    }

   private:
    detail::field_for_tensor_t<result_type> partial_results_;
    std::size_t                             particle_capacity_ = 0;
    std::size_t                             worker_capacity_   = 0;
};

}  // namespace libewald
