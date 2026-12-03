#pragma once
#include <libewald/direct.hpp>
// Test fixtures create fresh plans to check prepared evaluations against a rebuild.
namespace test_support
{
using namespace libewald;
template <detail::EwaldSummationKernel Kernel,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto direct(const PeriodicCell&                            cell,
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
    evaluate_into(plan,
                  positions,
                  sources,
                  results.view(),
                  zero_mode_context,
                  workspace,
                  neighbors,
                  executor);
    return results;
}

}  // namespace test_support

#ifdef LIBEWALD_HAS_FFTW
#include <libewald/particle_mesh.hpp>
#include <libewald/virial.hpp>
namespace test_support
{
// clang-format off
template <detail::EwaldSummationKernel Kernel,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField,
          HostFftBackend                FftBackend,
          MeshInterpolation             Interpolation = CubicBSplineMeshInterpolation>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto mesh(
    const PeriodicCell&                            cell,
    const Kernel&                                  kernel,
    const PositionField&                           positions,
    const SourceField&                             sources,
    EwaldCutoffs                                   cutoffs,
    GridShape                                      grid,
    const typename Kernel::zero_mode_context_type& zero_mode_context,
    FftBackend                                     fft_backend,
    Interpolation                                  interpolation = {})
    -> detail::field_for_tensor_t<typename Kernel::result_type>
// clang-format on
{
    detail::validate_cutoff(cutoffs.real_space);
    const OpenMPExecutor executor;

    const ParticleMeshPlan plan(cell,
                                kernel,
                                ParticleMeshParameters{
                                    .grid                    = grid,
                                    .reciprocal_space_cutoff = cutoffs.reciprocal_space,
                                    .real_space_cutoff       = cutoffs.real_space,
                                },
                                std::move(fft_backend),
                                std::move(interpolation));

    ParticleMeshWorkspace workspace(plan, executor.concurrency());

    detail::field_for_tensor_t<typename Kernel::result_type> results(positions.size());
    const AllPairsNeighborList                               neighbors(positions.size());
    evaluate_into(plan,
                  positions,
                  sources,
                  results.view(),
                  zero_mode_context,
                  workspace,
                  neighbors,
                  executor);
    return results;
}

// clang-format off
template <detail::ReciprocalSpaceSummationKernel Kernel,
          HostFftBackend                         FftBackend,
          MeshInterpolation                      Interpolation,
          detail::TensorFieldArgument            PositionField,
          detail::TensorFieldArgument            SourceField>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto mesh_reciprocal(
    const ParticleMeshPlan<Kernel, FftBackend, Interpolation>& plan,
    const PositionField&                                      positions,
    const SourceField&                                        sources)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
// clang-format on
{
    detail::field_for_tensor_t<typename Kernel::result_type> results(positions.size());
    ParticleMeshWorkspace                                    workspace(plan);
    particle_mesh_reciprocal_sum_into(
        plan, positions, sources, results.view(), workspace, SerialExecutor{});
    return results;
}

template <detail::EwaldSummationKernel Kernel,
          HostFftBackend               FftBackend,
          MeshInterpolation            Interpolation,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField,
          RealSpaceNeighborList        NeighborList,
          ExecutionPolicy              Executor,
          class EnergyFunction,
          class ZeroModeFactory>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] Tensor<double, 3, 3> mesh_virial(
    ParticleMeshPlan<Kernel, FftBackend, Interpolation>&      plan,
    const PositionField&                                      positions,
    const SourceField&                                        sources,
    const ZeroModeFactory&                                    zero_mode_factory,
    ParticleMeshWorkspace<Kernel, FftBackend, Interpolation>& workspace,
    const NeighborList&                                       neighbors,
    const Executor&                                           executor,
    const EnergyFunction&                                     energy_function,
    double                                                    strain_step = 1.0e-5)
{
    if (positions.size() != sources.size() || neighbors.particle_count() != positions.size())
    {
        throw std::invalid_argument("Position, source, and neighbor counts must match");
    }
    if (!workspace.supports(plan, executor.concurrency()))
    {
        throw std::invalid_argument("Particle-mesh workspace does not match the plan");
    }
    if (!std::isfinite(strain_step) || strain_step <= 0.0)
    {
        throw std::invalid_argument("Periodic-virial strain step must be positive and finite");
    }

    const auto base_cell = plan.cell();
    const auto evaluate_energy =
        [&](const PeriodicCell& strained_cell, const auto& strained_positions)
    {
        plan.update_cell(strained_cell);
        const auto zero_mode_context = zero_mode_factory(strained_cell);
        detail::field_for_tensor_t<typename Kernel::result_type> fields(positions.size());
        evaluate_into(plan,
                      strained_positions,
                      sources,
                      fields.view(),
                      zero_mode_context,
                      workspace,
                      neighbors,
                      executor);

        double energy = 0.0;
        for (std::size_t particle = 0; particle < sources.size(); ++particle)
        {
            energy += 0.5 * energy_function(sources[particle], fields[particle]);
        }
        return energy;
    };

    try
    {
        const auto result =
            periodic_virial_finite_difference(base_cell, positions, evaluate_energy, strain_step);
        plan.update_cell(base_cell);
        return result;
    }
    catch (...)
    {
        plan.update_cell(base_cell);
        throw;
    }
}

}  // namespace test_support
#endif
