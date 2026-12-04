#pragma once

/**
 * @file direct.hpp
 * @brief Complete serial or parallel Ewald summation.
 */

#include <cmath>
#include <cstddef>
#include <libewald/direct/plan.hpp>
#include <libewald/direct/workspace.hpp>
#include <libewald/execution.hpp>
#include <libewald/neighbor_list.hpp>
#include <libewald/summation/real_space.hpp>
#include <libewald/summation/reciprocal_space.hpp>
#include <libewald/summation/self_correction.hpp>
#include <libewald/summation/zero_mode.hpp>
#include <libewald/tensor_contraction.hpp>
#include <libewald/tensor_field.hpp>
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

template <class ResultType, HostExecutionPolicy Executor>
void clear_results(field_view_for_tensor_t<ResultType> results, const Executor& executor)
{
    if (results.empty())
    {
        return;
    }
    const auto offsets = logical_offsets<0, ResultType::rank>(results[0]);
    executor.for_each(results.size(),
                      [&](std::size_t particle)
                      {
                          auto result = results[particle];
                          for (std::size_t component = 0; component < ResultType::size; ++component)
                          {
                              result.data()[offsets[component]] = 0.0;
                          }
                      });
}

template <class Kernel,
          TensorFieldArgument   PositionField,
          TensorFieldArgument   SourceField,
          RealSpaceNeighborList NeighborList,
          HostExecutionPolicy   Executor>
void accumulate_real_space(
    const PeriodicCell<detail::kernel_scalar_t<Kernel>>&           cell,
    const Kernel&                                                  kernel,
    detail::kernel_scalar_t<Kernel>                                cutoff,
    const std::vector<Tensor<detail::kernel_scalar_t<Kernel>, 3>>& translations,
    const PositionField&                                           positions,
    const SourceField&                                             sources,
    const NeighborList&                                            neighbors,
    field_view_for_tensor_t<typename Kernel::result_type>          results,
    const Executor&                                                executor)
{
    const auto position_view = borrow_field(positions);
    const auto source_view   = borrow_field(sources);
    // Each target owns its result; only dispatch differs between backends.
    executor.for_each(positions.size(),
                      [&](std::size_t target)
                      {
                          accumulate_real_space_target(cell,
                                                       kernel,
                                                       cutoff,
                                                       translations.data(),
                                                       translations.size(),
                                                       position_view,
                                                       source_view,
                                                       neighbors,
                                                       target,
                                                       results[target]);
                      });
}

template <class Kernel,
          TensorFieldArgument PositionField,
          TensorFieldArgument SourceField,
          HostExecutionPolicy Executor>
void accumulate_reciprocal_space(const EwaldPlan<Kernel>&                              plan,
                                 const PositionField&                                  positions,
                                 const SourceField&                                    sources,
                                 field_view_for_tensor_t<typename Kernel::result_type> results,
                                 EwaldWorkspace<Kernel>&                               workspace,
                                 const Executor&                                       executor)
{
    using Real = kernel_scalar_t<Kernel>;
    workspace.validate(executor);
    evaluate_reciprocal<true>(plan.kernel(),
                              plan.reciprocal_vectors().data(),
                              plan.reciprocal_vectors().size(),
                              borrow_field(positions),
                              borrow_field(sources),
                              results,
                              workspace.modes(),
                              Real{1} / plan.cell().volume(),
                              executor);
}

template <class Kernel, TensorFieldArgument SourceField, HostExecutionPolicy Executor>
void accumulate_self_and_zero(const Kernel&                                         kernel,
                              const SourceField&                                    sources,
                              field_view_for_tensor_t<typename Kernel::result_type> results,
                              const typename Kernel::zero_mode_context_type& zero_mode_context,
                              const Executor&                                executor)
{
    using result_type = typename Kernel::result_type;
    if (sources.empty())
    {
        return;
    }
    const auto self_operator  = kernel.self();
    const auto zero_value     = kernel.zero_mode(zero_mode_context);
    const auto result_offsets = logical_offsets<0, result_type::rank>(results[0]);
    const auto zero_offsets   = logical_offsets<0, result_type::rank>(zero_value);

    executor.for_each(sources.size(),
                      [&](std::size_t particle)
                      {
                          const auto self_interaction =
                              contract_with_kernel(kernel, self_operator, sources[particle]);
                          auto result = results[particle];
                          for (std::size_t component = 0; component < result_type::size;
                               ++component)
                          {
                              result.data()[result_offsets[component]] +=
                                  -self_interaction.data()[component] +
                                  zero_value.data()[zero_offsets[component]];
                          }
                      });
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
 */
template <detail::EwaldSummationKernel Kernel,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField,
          RealSpaceNeighborList        NeighborList,
          HostExecutionPolicy          Executor>
    requires(SumExecutionPolicy<Executor> &&
             detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
void evaluate_into(const EwaldPlan<Kernel>&                                      plan,
                   const PositionField&                                          positions,
                   const SourceField&                                            sources,
                   detail::field_view_for_tensor_t<typename Kernel::result_type> results,
                   const typename Kernel::zero_mode_context_type&                zero_mode_context,
                   EwaldWorkspace<Kernel>&                                       workspace,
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

    workspace.validate(executor);
    using result_type = typename Kernel::result_type;
    detail::clear_results<result_type>(results, executor);
    detail::accumulate_real_space(plan.cell(),
                                  plan.kernel(),
                                  plan.real_space_cutoff(),
                                  plan.real_space_translations(),
                                  positions,
                                  sources,
                                  neighbors,
                                  results,
                                  executor);
    detail::accumulate_reciprocal_space(plan, positions, sources, results, workspace, executor);
    detail::accumulate_self_and_zero(plan.kernel(), sources, results, zero_mode_context, executor);
}

}  // namespace libewald
