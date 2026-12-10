#pragma once

/** @file ewald/direct/reciprocal_space.hpp
 * @brief Prepared CPU/CUDA nonzero reciprocal-space evaluation.
 */

#include <libewald/ewald/summation/reciprocal_space.hpp>

namespace libewald
{
/**
 * @brief Prepared nonzero reciprocal sum using backend-owned reduction accumulators.
 * @tparam Kernel Kernel with device-callable reciprocal methods when using CUDA.
 * @tparam Executor Host or CUDA executor implementing SumExecutionPolicy.
 *
 * Prepare an EwaldWorkspace with mode_count() entries. Evaluation first computes
 * each mode's structure factor and field, then reduces modes for each target.
 * All numerical tasks are shared by CPU and CUDA. Evaluation allocates nothing;
 * CUDA submits asynchronous work. Keep inputs, outputs, plan, workspace and stream
 * alive until completion. Workspaces must not be shared by concurrent calls.
 * Self correction and the zero mode are separate contributions.
 *
 * For each nonzero reciprocal lattice vector, the plan stores the real and
 * imaginary parts of the structure factor in separate real tensors:
 *
 * @f[
 *   S(\mathbf k) = \sum_j s_j e^{-i\mathbf k\cdot\mathbf r_j}
 *     = S_\mathrm{real}(\mathbf k) + i S_\mathrm{imag}(\mathbf k),
 * @f]
 *
 * where
 *
 * @f[
 *   S_\mathrm{real}(\mathbf k) =
 *     \sum_j s_j\cos(\mathbf k\cdot\mathbf r_j),\qquad
 *   S_\mathrm{imag}(\mathbf k) =
 *     -\sum_j s_j\sin(\mathbf k\cdot\mathbf r_j).
 * @f]
 *
 * Write the reciprocal operator as
 *
 * @f[
 *   \widetilde T_\mathrm{lr}(\mathbf k) = A(\mathbf k) + iB(\mathbf k).
 * @f]
 *
 * Applying it to the structure factor gives real and imaginary mode values
 *
 * @f[
 *   M_\mathrm{real} = A:S_\mathrm{real} - B:S_\mathrm{imag},\qquad
 *   M_\mathrm{imag} = A:S_\mathrm{imag} + B:S_\mathrm{real}.
 * @f]
 *
 * The output field is the real part of the conventional complex expression
 *
 * @f[
 *   y_i^{\mathrm{reciprocal}}
 *   = \frac{1}{V}\operatorname{Re}\!\left[
 *       \sum_{\mathbf k\ne 0} e^{i\mathbf k\cdot\mathbf r_i}
 *       \widetilde T_\mathrm{lr}(\mathbf k) : S(\mathbf k)
 *     \right]
 *   = \frac{1}{V}\sum_{\mathbf k\ne 0}
 *       \left[M_\mathrm{real}(\mathbf k)\cos(\mathbf k\cdot\mathbf r_i)
 *       - M_\mathrm{imag}(\mathbf k)\sin(\mathbf k\cdot\mathbf r_i)\right].
 * @f]
 *
 * The split real representation avoids complex storage in the summation loop.
 * The reciprocal-vector generator supplies both members of every ``+k`` and
 * ``-k`` pair. The zero mode and self correction are separate contributions
 * and are not applied here. A finite zero mode still belongs in the complete
 * Ewald sum and is evaluated through ``zero_mode_into``.
 */
template <detail::ReciprocalSpaceSummationKernel Kernel, SumExecutionPolicy Executor>
class ReciprocalSpacePlan
{
    using Backend = detail::ExecutionStorage<Executor>;

   public:
    /// @brief Scalar precision selected by the kernel.
    using scalar_type = detail::kernel_scalar_t<Kernel>;
    /// @brief Periodic geometry in that precision.
    using cell_type = PeriodicCell<scalar_type>;

    /** @brief Generate and upload reciprocal vectors; retains no executor instance. */
    ReciprocalSpacePlan(cell_type cell, Kernel kernel, scalar_type cutoff, const Executor& executor)
        : cell_(cell), kernel_(std::move(kernel)), cutoff_(cutoff)
    {
        update_cell(cell, executor);
    }

    /** @brief Rebuild vectors; prepare the workspace again if mode_count() grows.
     * @param cell Replacement periodic geometry.
     * @param executor Execution context; finish outstanding uses on other streams first.
     */
    void update_cell(cell_type cell, const Executor& executor)
    {
        Backend::validate(vectors_, executor);
        executor.synchronize();
        auto vectors = Backend::upload(reciprocal_space_vectors(cell, cutoff_), executor);
        vectors_     = std::move(vectors);
        cell_        = cell;
    }

    /// @brief Number of nonzero reciprocal vectors, including both signs.
    [[nodiscard]] std::size_t mode_count() const noexcept { return vectors_.size(); }

    /** @brief Overwrite a field with its nonzero reciprocal contribution.
     * @param positions Cartesian coordinate views in executor-accessible memory.
     * @param sources Source tensor views with matching count and precision.
     * @param results Output view; components must be disjoint and not alias inputs.
     * @param workspace Mode storage prepared for mode_count().
     * @param executor Execution context for this call; never retained.
     * @throws std::invalid_argument If counts, workspace capacity or devices differ.
     */
    template <class Position,
              class Source,
              class Result,
              std::size_t... SourceAxes,
              std::size_t... ResultAxes>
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
                       EwaldWorkspace<Kernel, Executor>&      workspace,
                       const Executor&                        executor) const
    {
        if (positions.size() != sources.size() || positions.size() != results.size())
            throw std::invalid_argument("Position, source, and result counts must match");
        if (!workspace.supports(mode_count()))
            throw std::invalid_argument("Reciprocal workspace has insufficient mode capacity");
        Backend::validate(vectors_, executor);
        workspace.validate(executor);
        detail::evaluate_reciprocal<false>(kernel_,
                                           vectors_.data(),
                                           mode_count(),
                                           positions,
                                           sources,
                                           results,
                                           workspace.modes(),
                                           scalar_type{1} / cell_.volume(),
                                           executor);
    }

   private:
    cell_type                                                           cell_;
    Kernel                                                              kernel_;
    scalar_type                                                         cutoff_;
    typename Backend::template Buffer<typename Kernel::coordinate_type> vectors_;
};
}  // namespace libewald
