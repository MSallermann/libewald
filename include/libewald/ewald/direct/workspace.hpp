#pragma once

/** @file ewald/direct/workspace.hpp
 * @brief Caller-owned reciprocal-mode storage, independent of particle and worker counts.
 */

#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/detail/execution_storage.hpp>

namespace libewald
{
/**
 * @brief Reusable reciprocal-mode values for an Ewald kernel.
 * @tparam Kernel Analytical kernel type.
 * @tparam Executor Selects host or device storage; no executor instance is retained.
 *
 * Capacity counts reciprocal vectors, not particles or workers. Call prepare()
 * after cell changes if the number of modes grows. Evaluations allocate nothing;
 * use a separate workspace for concurrent calls and finish queued uses before
 * preparing or destroying it. CPU workspaces work with either host executor.
 */
template <EwaldKernel Kernel, ExecutionPolicy Executor = OpenMPExecutor>
class EwaldWorkspace
{
    using Backend = detail::ExecutionStorage<Executor>;

   public:
    /// @brief Field type accumulated by this kernel.
    using result_type = typename Kernel::result_type;
    /// @brief Split-complex field value stored for each nonzero reciprocal mode.
    using mode_type = SplitComplexOperator<result_type>;
    /// @brief Construct an empty workspace.
    EwaldWorkspace() = default;

    /** @brief Prepare capacity for the supplied reciprocal-vector count. */
    template <ExecutionPolicy Execution>
    EwaldWorkspace(std::size_t mode_capacity, const Execution& executor)
    {
        prepare(mode_capacity, executor);
    }

    /** @brief Grow storage outside evaluation; synchronizes before replacing buffers.
     * @param mode_capacity Required reciprocal-vector capacity.
     * @param executor Execution context on the storage's device/memory space.
     */
    template <ExecutionPolicy Execution>
    void prepare(std::size_t mode_capacity, const Execution& executor)
    {
        using Storage = detail::ExecutionStorage<Execution>;
        validate(executor);
        if (mode_capacity <= modes_.size()) return;
        executor.synchronize();
        modes_ = Storage::template allocate<mode_type>(mode_capacity, executor);
    }

    /// @brief Whether the reciprocal-vector count fits without allocation.
    [[nodiscard]] bool supports(std::size_t mode_count) const noexcept
    {
        return mode_count <= modes_.size();
    }
    /// @brief Return prepared reciprocal-vector capacity.
    [[nodiscard]] std::size_t mode_capacity() const noexcept { return modes_.size(); }
    /// @brief Borrow writable mode values in the executor's accessible memory.
    [[nodiscard]] mode_type* modes() noexcept { return modes_.data(); }
    /// @brief Verify that the execution context can use this workspace.
    template <ExecutionPolicy Execution>
    void validate(const Execution& executor) const
    {
        detail::ExecutionStorage<Execution>::validate(modes_, executor);
    }

   private:
    typename Backend::template Buffer<mode_type> modes_;
};
}  // namespace libewald
