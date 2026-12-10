#pragma once

/** @file ewald/real_space.hpp
 * @brief Uniform prepared CPU/CUDA real-space evaluation.
 */

#include <libewald/detail/execution_storage.hpp>
#include <libewald/ewald/summation/real_space.hpp>

namespace libewald
{
/**
 * @brief Prepared real-space contribution using the selected executor.
 * @tparam Kernel Analytical kernel; CUDA requires device-callable numerical methods.
 * @tparam Executor SerialExecutor, OpenMPExecutor, or CudaExecutor.
 *
 * The executor selects translation storage and dispatch; the numerical
 * implementation is shared. CPU execution completes before return; CUDA
 * execution is asynchronous on the borrowed stream. Views must address memory
 * accessible to that executor. Output components must be disjoint and must not
 * alias inputs. Keep buffers, plan, neighbor storage, and stream alive until
 * queued work completes. CUDA captures must be trivially copyable.
 *
 * This plan overwrites the real-space contribution only, including noncentral
 * self images. It does not evaluate reciprocal, self-correction, or zero modes.
 *
 * For target ``i`` and source ``j``, the displacement passed to the kernel is
 * ``positions[i] - positions[j] + A * n``. The plan evaluates
 *
 * @f[
 *   y_i^{\mathrm{real}} =
 *   \sum_j \sum_{\mathbf n}'
 *   T_\mathrm{sr}(\mathbf r_i - \mathbf r_j + A\mathbf n) s_j.
 * @f]
 *
 * The prime excludes only the ``i == j`` and ``n == 0`` self interaction.
 * Nonzero periodic images of a particle remain part of the sum.
 */
template <detail::RealSpaceSummationKernel Kernel, ExecutionPolicy Executor>
class RealSpacePlan
{
    using Backend = detail::ExecutionStorage<Executor>;

   public:
    /// Precision selected by the kernel.
    using scalar_type = detail::kernel_scalar_t<Kernel>;
    /// Periodic geometry in the kernel precision.
    using cell_type = PeriodicCell<scalar_type>;

    /** @brief Prepare translations in the executor's memory space.
     * @param cell Periodic simulation geometry.
     * @param kernel Analytical interaction kernel, owned by value.
     * @param cutoff Positive finite spherical real-space cutoff.
     * @param executor Execution context for preparation; not retained.
     */
    RealSpacePlan(cell_type cell, Kernel kernel, scalar_type cutoff, const Executor& executor)
        : cell_(cell), kernel_(std::move(kernel)), cutoff_(cutoff)
    {
        update_cell(cell, executor);
    }

    /** @brief Wait for queued work and rebuild translations for the new cell.
     * @param cell Replacement geometry; update positions and rebuild neighbors separately.
     * @param executor Execution context; finish uses on other streams before updating.
     * @note Preparation may allocate and synchronize; evaluation never does so.
     */
    void update_cell(cell_type cell, const Executor& executor)
    {
        Backend::validate(translations_, executor);
        Backend::synchronize(executor);
        auto translations =
            Backend::upload(real_space_lattice_translations(cell, cutoff_), executor);
        translations_ = std::move(translations);
        cell_         = cell;
    }

    /** @brief Evaluate into a caller-owned field using explicit candidate neighbors.
     * @param positions Cartesian particle positions, possibly unwrapped and strided.
     * @param sources Source tensors with matching particle count and precision.
     * @param results Writable result view, with disjoint storage and matching count.
     * @param neighbors Valid full directed candidate list; use view() for an owning Verlet list.
     * @param executor Execution context for this evaluation; not retained.
     * @throws std::invalid_argument If field or neighbor-list counts differ.
     * @note CUDA callers include backends/cuda.hpp and compile as CUDA C++20.
     */
    template <class Position,
              class Source,
              class Result,
              std::size_t... SourceAxes,
              std::size_t... ResultAxes,
              RealSpaceNeighborList Neighbors>
        requires(detail::field_matches_tensor<TensorFieldView<Position, 3>,
                                              typename Kernel::coordinate_type>() &&
                 detail::field_matches_tensor<TensorFieldView<Source, SourceAxes...>,
                                              typename Kernel::source_type>() &&
                 detail::field_matches_tensor<TensorFieldView<Result, ResultAxes...>,
                                              typename Kernel::result_type>() &&
                 !std::is_const_v<Result>)
    void evaluate_into(TensorFieldView<Position, 3>           positions,
                       TensorFieldView<Source, SourceAxes...> sources,
                       TensorFieldView<Result, ResultAxes...> results,
                       const Neighbors&                       neighbors,
                       const Executor&                        executor) const
    {
        if (positions.size() != sources.size() || positions.size() != results.size() ||
            positions.size() != neighbors.particle_count())
            throw std::invalid_argument("Position, source, result, and neighbor counts must match");
        Backend::validate(translations_, executor);
        using Task = detail::RealSpaceTarget<Kernel,
                                             decltype(positions),
                                             decltype(sources),
                                             Neighbors,
                                             decltype(results),
                                             Executor>;
        const Task task{cell_,
                        kernel_,
                        cutoff_,
                        translations_.data(),
                        translations_.size(),
                        positions,
                        sources,
                        neighbors,
                        results};
        Backend::for_each(positions.size(), task, executor);
    }

   private:
    cell_type                                                           cell_;
    Kernel                                                              kernel_;
    scalar_type                                                         cutoff_;
    typename Backend::template Buffer<typename Kernel::coordinate_type> translations_;
};
}  // namespace libewald
