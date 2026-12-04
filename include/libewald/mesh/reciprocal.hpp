#pragma once

/** @file reciprocal.hpp
 * @brief Reciprocal mesh evaluation using a prepared plan and workspace.
 */
#include <libewald/mesh/plan.hpp>

namespace libewald
{
/**
 * @brief Evaluate an FFT particle-mesh reciprocal sum into existing storage.
 *
 * Sources are scattered onto the fractional cell grid by the plan's
 * interpolation policy. The existing analytical reciprocal operator and the
 * policy's two-sided assignment-window correction are applied at every active
 * Fourier mode. The inverse-transformed result is gathered with the same
 * interpolation policy.
 *
 * The function performs no allocation. The zero mode, self correction, and
 * real-space contribution are deliberately outside this reciprocal evaluator.
 */
// clang-format currently produces an unreadable constrained function signature.
// clang-format off
template <detail::ReciprocalSpaceSummationKernel Kernel,
          HostFftBackend                         FftBackend,
          MeshInterpolation                      Interpolation,
          detail::TensorFieldArgument            PositionField,
          detail::TensorFieldArgument            SourceField,
          ExecutionPolicy                        Executor>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
void particle_mesh_reciprocal_sum_into(
    const ParticleMeshPlan<Kernel, FftBackend, Interpolation>&                    plan,
    const PositionField&                                                         positions,
    const SourceField&                                                           sources,
    detail::field_view_for_tensor_t<typename Kernel::result_type>                results,
    ParticleMeshWorkspace<Kernel, FftBackend, Interpolation>&                    workspace,
    const Executor&                                                              executor)
// clang-format on
{
    using scalar_type = detail::kernel_scalar_t<Kernel>;
    using source_type = typename Kernel::source_type;
    using result_type = typename Kernel::result_type;

    if (positions.size() != sources.size() || positions.size() != results.size())
    {
        throw std::invalid_argument("Position, source, and result counts must match");
    }
    const std::size_t worker_count = executor.concurrency();
    if (!workspace.supports(plan, worker_count))
    {
        throw std::invalid_argument("Particle-mesh workspace does not match the plan");
    }

    auto& source_grid = workspace.source_grid();
    auto& result_grid = workspace.result_grid();
    result_grid.clear();

    const auto shape       = plan.parameters().grid;
    const auto point_count = plan.point_count();

    executor.for_each(
        worker_count,
        [&](std::size_t worker, std::size_t executor_worker)
        {
            static_cast<void>(executor_worker);
            auto& private_grid = workspace.source_grid(worker);
            private_grid.clear();
            const std::size_t first_particle = positions.size() * worker / worker_count;
            const std::size_t last_particle  = positions.size() * (worker + 1) / worker_count;
            if (first_particle != last_particle)
            {
                scatter_to_mesh_range(plan.interpolation(),
                                      plan.cell(),
                                      shape,
                                      positions,
                                      sources,
                                      first_particle,
                                      last_particle,
                                      private_grid);
            }
        });
    executor.for_each(source_grid.size(),
                      [&](std::size_t index, std::size_t worker)
                      {
                          static_cast<void>(worker);
                          scalar_type real_value = 0.0;
                          for (std::size_t private_worker = 0; private_worker < worker_count;
                               ++private_worker)
                          {
                              real_value += workspace.source_grid(private_worker).real(index);
                          }
                          source_grid.real(index)      = real_value;
                          source_grid.imaginary(index) = 0.0;
                      });
    if (positions.empty())
    {
        return;
    }

    plan.forward_plan().execute(source_grid);
    const scalar_type inverse_volume = scalar_type{1} / plan.cell().volume();
    executor.for_each(
        point_count,
        [&](std::size_t point, std::size_t worker)
        {
            static_cast<void>(worker);
            if (!plan.mode_is_active(point))
            {
                return;
            }

            source_type structure_real;
            source_type structure_imaginary;
            for (std::size_t component = 0; component < source_type::size; ++component)
            {
                const std::size_t grid_index          = component * point_count + point;
                structure_real.data()[component]      = source_grid.real(grid_index);
                structure_imaginary.data()[component] = source_grid.imaginary(grid_index);
            }

            const auto mode = detail::apply_reciprocal_operator(plan.kernel(),
                                                                plan.reciprocal_operator(point),
                                                                structure_real,
                                                                structure_imaginary);
            const scalar_type scale = inverse_volume * plan.reciprocal_correction(point);
            for (std::size_t component = 0; component < result_type::size; ++component)
            {
                const std::size_t grid_index      = component * point_count + point;
                result_grid.real(grid_index)      = scale * mode.real.data()[component];
                result_grid.imaginary(grid_index) = scale * mode.imaginary.data()[component];
            }
        });
    plan.backward_plan().execute(result_grid);

    gather_from_mesh(
        plan.interpolation(), plan.cell(), shape, positions, result_grid, results, executor);
}

}  // namespace libewald
