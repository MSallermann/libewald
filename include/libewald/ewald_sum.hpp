#pragma once

/**
 * @file ewald_sum.hpp
 * @brief Complete serial or parallel Ewald summation.
 */

#include <cmath>
#include <cstddef>
#include <libewald/ewald_plan.hpp>
#include <libewald/ewald_workspace.hpp>
#include <libewald/execution.hpp>
#include <libewald/neighbor_list.hpp>
#include <libewald/real_space_sum.hpp>
#include <libewald/reciprocal_space_sum.hpp>
#include <libewald/self_correction.hpp>
#include <libewald/tensor_contraction.hpp>
#include <libewald/tensor_field.hpp>
#include <libewald/zero_mode.hpp>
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

template <class ResultType, ExecutionPolicy Executor>
void clear_results(field_view_for_tensor_t<ResultType> results, const Executor& executor)
{
    if (results.empty())
    {
        return;
    }
    const auto offsets = logical_offsets<0, ResultType::rank>(results[0]);
    executor.for_each(results.size(),
                      [&](std::size_t particle, std::size_t worker)
                      {
                          static_cast<void>(worker);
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
          ExecutionPolicy       Executor>
void accumulate_real_space(const PeriodicCell&                                   cell,
                           const Kernel&                                         kernel,
                           double                                                cutoff,
                           const std::vector<PeriodicCell::vector_type>&         translations,
                           const PositionField&                                  positions,
                           const SourceField&                                    sources,
                           const NeighborList&                                   neighbors,
                           field_view_for_tensor_t<typename Kernel::result_type> results,
                           const Executor&                                       executor)
{
    using coordinate_type = typename Kernel::coordinate_type;
    using result_type     = typename Kernel::result_type;
    if (results.empty())
    {
        return;
    }
    const auto result_offsets = logical_offsets<0, result_type::rank>(results[0]);

    // Targets own disjoint result tensors, so the complete source and image
    // loops require no synchronization.
    executor.for_each(
        positions.size(),
        [&](std::size_t target, std::size_t worker)
        {
            static_cast<void>(worker);
            auto target_result = results[target];
            for (const std::size_t source : neighbors.neighbors(target))
            {
                coordinate_type displacement;
                for (std::size_t axis = 0; axis < coordinate_type::size; ++axis)
                {
                    displacement(axis) = positions[target](axis) - positions[source](axis);
                }

                for_each_cached_real_space_vector(
                    cell,
                    displacement,
                    translations,
                    cutoff,
                    [&](const auto& image)
                    {
                        if (target == source && is_zero_vector(image))
                        {
                            return;
                        }

                        const auto contribution =
                            contract_with_kernel(kernel, kernel.real_space(image), sources[source]);
                        for (std::size_t component = 0; component < result_type::size; ++component)
                        {
                            target_result.data()[result_offsets[component]] +=
                                contribution.data()[component];
                        }
                    });
            }
        });
}

template <class Kernel,
          TensorFieldArgument PositionField,
          TensorFieldArgument SourceField,
          ExecutionPolicy     Executor>
void accumulate_reciprocal_space(const EwaldPlan<Kernel>&                              plan,
                                 const PositionField&                                  positions,
                                 const SourceField&                                    sources,
                                 field_view_for_tensor_t<typename Kernel::result_type> results,
                                 EwaldWorkspace<Kernel>&                               workspace,
                                 const Executor&                                       executor)
{
    using source_type = typename Kernel::source_type;
    using result_type = typename Kernel::result_type;
    if (positions.empty())
    {
        return;
    }

    const std::size_t worker_count   = executor.concurrency();
    const auto        source_offsets = logical_offsets<0, source_type::rank>(sources[0]);
    const auto        result_offsets = logical_offsets<0, result_type::rank>(results[0]);

    // Each reciprocal-vector task writes only to its worker's slice. Clearing
    // all active slices also covers workers that receive no reciprocal vector.
    executor.for_each(worker_count * positions.size(),
                      [&](std::size_t index, std::size_t worker)
                      {
                          static_cast<void>(worker);
                          const std::size_t partial_worker = index / positions.size();
                          const std::size_t particle       = index % positions.size();
                          auto partial = workspace.partial_result(partial_worker, particle);
                          for (std::size_t component = 0; component < result_type::size;
                               ++component)
                          {
                              partial.data()[component] = 0.0;
                          }
                      });

    const double inverse_volume = 1.0 / plan.cell().volume();
    executor.for_each(
        plan.reciprocal_vectors().size(),
        [&](std::size_t wavevector_index, std::size_t worker)
        {
            const auto& wavevector = plan.reciprocal_vectors()[wavevector_index];
            source_type structure_real;
            source_type structure_imag;

            for (std::size_t particle = 0; particle < positions.size(); ++particle)
            {
                const double phase        = reciprocal_phase(wavevector, positions[particle]);
                const double cosine_phase = std::cos(phase);
                const double sine_phase   = std::sin(phase);
                const auto   source       = sources[particle];
                for (std::size_t component = 0; component < source_type::size; ++component)
                {
                    const double source_value = source.data()[source_offsets[component]];
                    structure_real.data()[component] += source_value * cosine_phase;
                    structure_imag.data()[component] -= source_value * sine_phase;
                }
            }

            const auto tensor_operator = plan.kernel().reciprocal_space(wavevector);
            const auto mode            = apply_reciprocal_operator(
                plan.kernel(), tensor_operator, structure_real, structure_imag);
            for (std::size_t target = 0; target < positions.size(); ++target)
            {
                const double phase        = reciprocal_phase(wavevector, positions[target]);
                const double cosine_phase = std::cos(phase);
                const double sine_phase   = std::sin(phase);
                auto         partial      = workspace.partial_result(worker, target);
                for (std::size_t component = 0; component < result_type::size; ++component)
                {
                    partial.data()[component] +=
                        inverse_volume * (mode.real.data()[component] * cosine_phase -
                                          mode.imaginary.data()[component] * sine_phase);
                }
            }
        });

    // Reduce worker slices in a fixed order. Different target particles remain
    // independent and are therefore reduced in parallel.
    executor.for_each(
        positions.size(),
        [&](std::size_t particle, std::size_t worker)
        {
            static_cast<void>(worker);
            auto result = results[particle];
            for (std::size_t partial_worker = 0; partial_worker < worker_count; ++partial_worker)
            {
                const auto partial = workspace.partial_result(partial_worker, particle);
                for (std::size_t component = 0; component < result_type::size; ++component)
                {
                    result.data()[result_offsets[component]] += partial.data()[component];
                }
            }
        });
}

template <class Kernel, TensorFieldArgument SourceField, ExecutionPolicy Executor>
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
                      [&](std::size_t particle, std::size_t worker)
                      {
                          static_cast<void>(worker);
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

template <detail::EwaldSummationKernel Kernel,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField,
          RealSpaceNeighborList        NeighborList,
          ExecutionPolicy              Executor>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
void ewald_sum_into_with_neighbors(
    const EwaldPlan<Kernel>&                                      plan,
    const PositionField&                                          positions,
    const SourceField&                                            sources,
    detail::field_view_for_tensor_t<typename Kernel::result_type> results,
    const typename Kernel::zero_mode_context_type&                zero_mode_context,
    EwaldWorkspace<Kernel>&                                       workspace,
    const NeighborList&                                           neighbors,
    const Executor&                                               executor)
{
    validate_ewald_fields<Kernel>(positions, sources, results);
    if (neighbors.particle_count() != positions.size())
    {
        throw std::invalid_argument("Neighbor-list and field particle counts must match");
    }
    if (!workspace.supports(positions.size(), executor.concurrency()))
    {
        throw std::invalid_argument("Ewald workspace is smaller than the evaluation requires");
    }

    using result_type = typename Kernel::result_type;
    clear_results<result_type>(results, executor);
    accumulate_real_space(plan.cell(),
                          plan.kernel(),
                          plan.real_space_cutoff(),
                          plan.real_space_translations(),
                          positions,
                          sources,
                          neighbors,
                          results,
                          executor);
    accumulate_reciprocal_space(plan, positions, sources, results, workspace, executor);
    accumulate_self_and_zero(plan.kernel(), sources, results, zero_mode_context, executor);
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
          ExecutionPolicy              Executor>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
void ewald_sum_into(const EwaldPlan<Kernel>&                                      plan,
                    const PositionField&                                          positions,
                    const SourceField&                                            sources,
                    detail::field_view_for_tensor_t<typename Kernel::result_type> results,
                    const typename Kernel::zero_mode_context_type&                zero_mode_context,
                    EwaldWorkspace<Kernel>&                                       workspace,
                    const NeighborList&                                           neighbors,
                    const Executor&                                               executor)
{
    detail::ewald_sum_into_with_neighbors(
        plan, positions, sources, results, zero_mode_context, workspace, neighbors, executor);
}

/**
 * @brief Evaluate a complete Ewald sum using an allocating convenience API.
 *
 * Repeated performance-sensitive evaluations should construct ``EwaldPlan``,
 * ``EwaldWorkspace``, and an output field once and call ``ewald_sum_into``.
 */
template <detail::EwaldSummationKernel Kernel,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto ewald_sum(const PeriodicCell&                            cell,
                             const Kernel&                                  kernel,
                             const PositionField&                           positions,
                             const SourceField&                             sources,
                             EwaldCutoffs                                   cutoffs,
                             const typename Kernel::zero_mode_context_type& zero_mode_context)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
{
    const OpenMPExecutor   executor;
    const EwaldPlan        plan(cell, kernel, cutoffs);
    EwaldWorkspace<Kernel> workspace(positions.size(), executor.concurrency());
    detail::field_for_tensor_t<typename Kernel::result_type> results(positions.size());
    const AllPairsNeighborList                               neighbors(positions.size());
    ewald_sum_into(plan,
                   positions,
                   sources,
                   results.view(),
                   zero_mode_context,
                   workspace,
                   neighbors,
                   executor);
    return results;
}

}  // namespace libewald
