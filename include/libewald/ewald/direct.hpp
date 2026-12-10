#pragma once

/**
 * @file ewald/direct.hpp
 * @brief Complete serial or parallel Ewald summation.
 */

#include <cmath>
#include <cstddef>
#include <libewald/core/execution.hpp>
#include <libewald/core/neighbor_list.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/ewald/direct/plan.hpp>
#include <libewald/ewald/direct/workspace.hpp>
#include <libewald/ewald/summation/real_space.hpp>
#include <libewald/ewald/summation/reciprocal_space.hpp>
#include <libewald/ewald/summation/self_correction.hpp>
#include <libewald/ewald/summation/zero_mode.hpp>
#include <stdexcept>
#include <vector>

namespace libewald
{
namespace detail
{
/// @brief Kernel accepted by every contribution of the complete Ewald sum.
template <class Kernel>
concept EwaldSummationKernel =
    RealSpaceSummationKernel<Kernel> && ReciprocalSpaceSummationKernel<Kernel> &&
    SelfCorrectionKernel<Kernel> && ZeroModeKernel<Kernel>;

template <class Kernel, TensorFieldArgument PositionField, TensorFieldArgument SourceField>
void validate_ewald_fields(const PositionField&                                         positions,
                           const SourceField&                                           sources,
                           const field_view_for_tensor_t<typename Kernel::result_type>& results)
{
    if (positions.size() != sources.size() || positions.size() != results.size())
    {
        throw std::invalid_argument("Position, source, and result counts must match");
    }
}

template <class Kernel,
          TensorFieldArgument   PositionField,
          TensorFieldArgument   SourceField,
          RealSpaceNeighborList NeighborList,
          ExecutionPolicy       Executor,
          class Translations>
void accumulate_real_space(const PeriodicCell<detail::kernel_scalar_t<Kernel>>&  cell,
                           const Kernel&                                         kernel,
                           detail::kernel_scalar_t<Kernel>                       cutoff,
                           const Translations&                                   translations,
                           const PositionField&                                  positions,
                           const SourceField&                                    sources,
                           const NeighborList&                                   neighbors,
                           field_view_for_tensor_t<typename Kernel::result_type> results,
                           const Executor&                                       executor)
{
    const auto position_view = borrow_field(positions);
    const auto source_view   = borrow_field(sources);
    executor.for_each(positions.size(),
                      RealSpaceTarget<Kernel,
                                      decltype(position_view),
                                      decltype(source_view),
                                      NeighborList,
                                      decltype(results),
                                      Executor,
                                      true>{cell,
                                            kernel,
                                            cutoff,
                                            translations.data(),
                                            translations.size(),
                                            position_view,
                                            source_view,
                                            neighbors,
                                            results});
}

template <class Kernel, TensorFieldArgument SourceField, ExecutionPolicy Executor>
void accumulate_self_and_zero(const Kernel&                                         kernel,
                              const SourceField&                                    sources,
                              field_view_for_tensor_t<typename Kernel::result_type> results,
                              const typename Kernel::zero_mode_context_type& zero_mode_context,
                              const Executor&                                executor)
{
    if (sources.empty())
    {
        return;
    }
    const auto self_operator = kernel.self();
    const auto zero_value    = kernel.zero_mode(zero_mode_context);
    const auto source_view   = borrow_field(sources);
    executor.for_each(
        sources.size(),
        SelfAndZeroCorrection<Kernel, decltype(source_view), decltype(results), Executor, true>{
            kernel, self_operator, zero_value, source_view, results});
}

}  // namespace detail

/**
 * @brief Evaluate a prepared Ewald plan into caller-owned output storage.
 * @tparam NeighborList Candidate source-index provider satisfying
 * ``RealSpaceNeighborList``.
 * @param plan Prepared cell, kernel, cutoffs, and reciprocal vectors.
 * @param positions Cartesian particle positions.
 * @param sources Source tensors carried by the particles.
 * @param results Output field overwritten with the complete result.
 * @param zero_mode_context Kernel-specific global information for the zero mode.
 * @param workspace Caller-owned reciprocal accumulation storage.
 * @param neighbors Duplicate-free candidate source indices for each target.
 * @param executor Loop executor used by every independent stage.
 *
 * The neighbor list must have been built for this cell and real-space cutoff.
 * Its validity is the caller's responsibility; ``VerletNeighborList`` provides
 * ``needs_rebuild`` for the built-in skin-based implementation.
 * Pass ``AllPairsNeighborList(positions.size())`` for the unfiltered direct
 * path.
 *
 * CUDA views and neighbor rows must address device-accessible memory. The plan
 * and workspace use the same executor type; no executor is retained. Evaluation
 * allocates nothing and queues stages on the supplied CUDA stream without
 * waiting. Keep plan, workspace, inputs, outputs, neighbors and stream alive
 * until completion; outputs must not alias inputs. Each concurrent evaluation
 * needs separate workspace and output storage. The zero-mode context is
 * caller-provided host data, consumed during this call, never inferred from
 * device sources. kernel.self() and kernel.zero_mode(context) run on the host;
 * their values and the kernel's contraction must be usable on the selected backend.
 */
template <detail::EwaldSummationKernel Kernel,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField,
          RealSpaceNeighborList        NeighborList,
          SumExecutionPolicy           Executor>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
void evaluate_into(const EwaldPlan<Kernel, Executor>&                            plan,
                   const PositionField&                                          positions,
                   const SourceField&                                            sources,
                   detail::field_view_for_tensor_t<typename Kernel::result_type> results,
                   const typename Kernel::zero_mode_context_type&                zero_mode_context,
                   EwaldWorkspace<Kernel, Executor>&                             workspace,
                   const NeighborList&                                           neighbors,
                   const Executor&                                               executor)
{
    detail::validate_ewald_fields<Kernel>(positions, sources, results);
    if (neighbors.particle_count() != positions.size())
    {
        throw std::invalid_argument("Neighbor-list and field particle counts must match");
    }
    if (!workspace.supports(plan.reciprocal_vectors().size()))
    {
        throw std::invalid_argument("Ewald workspace is smaller than the evaluation requires");
    }

    plan.validate(executor);
    workspace.validate(executor);
    // Validate all host metadata before submitting any work. The ordered stages
    // overwrite real space, then add nonzero reciprocal modes and corrections.
    const auto position_view = detail::borrow_field(positions);
    const auto source_view   = detail::borrow_field(sources);
    executor.for_each(positions.size(),
                      detail::RealSpaceTarget<Kernel,
                                              decltype(position_view),
                                              decltype(source_view),
                                              NeighborList,
                                              decltype(results),
                                              Executor>{plan.cell(),
                                                        plan.kernel(),
                                                        plan.real_space_cutoff(),
                                                        plan.real_space_translations().data(),
                                                        plan.real_space_translations().size(),
                                                        position_view,
                                                        source_view,
                                                        neighbors,
                                                        results});
    using Real = detail::kernel_scalar_t<Kernel>;
    detail::evaluate_reciprocal<true>(plan.kernel(),
                                      plan.reciprocal_vectors().data(),
                                      plan.reciprocal_vectors().size(),
                                      position_view,
                                      source_view,
                                      results,
                                      workspace.modes(),
                                      Real{1} / plan.cell().volume(),
                                      executor);
    detail::accumulate_self_and_zero(plan.kernel(), sources, results, zero_mode_context, executor);
}

}  // namespace libewald
