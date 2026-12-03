#pragma once

/**
 * @file periodic_virial.hpp
 * @brief Periodic virials from cell derivatives of a total-energy evaluator.
 */

#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/ewald_plan.hpp>
#include <libewald/execution.hpp>
#include <libewald/lattice_vectors.hpp>
#include <libewald/multipole_observables.hpp>
#include <libewald/neighbor_list.hpp>
#include <libewald/particle_mesh_ewald_sum.hpp>
#include <libewald/periodic_cell.hpp>
#include <libewald/real_space_sum.hpp>
#include <libewald/reciprocal_space_sum.hpp>
#include <libewald/tensor_field.hpp>
#include <stdexcept>

namespace libewald
{
namespace detail
{
/** @brief Energy callback accepted by the finite-difference virial evaluator. */
template <class Evaluator>
concept PeriodicEnergyEvaluator = requires(
    const Evaluator& evaluator, const PeriodicCell& cell, const TensorField<double, 3>& positions) {
    { evaluator(cell, positions) } -> std::convertible_to<double>;
};

/** @brief Scalar pair-energy kernel with analytic cell-strain operators. */
template <class Kernel>
concept AnalyticPeriodicVirialKernel =
    EwaldKernel<Kernel> && (Kernel::source_type::size == 1) &&
    requires(const Kernel&                                  kernel,
             const typename Kernel::coordinate_type&        coordinate,
             const typename Kernel::zero_mode_context_type& context) {
        { kernel.real_space_virial(coordinate) } -> std::same_as<Tensor<double, 3, 3>>;
        { kernel.reciprocal_space_virial(coordinate) } -> std::same_as<Tensor<double, 3, 3>>;
        { kernel.self_virial() } -> std::same_as<Tensor<double, 3, 3>>;
        { kernel.zero_mode_virial(context) } -> std::same_as<Tensor<double, 3, 3>>;
    };

template <class Kernel,
          HostFftBackend              FftBackend,
          MeshInterpolation           Interpolation,
          detail::TensorFieldArgument PositionField,
          detail::TensorFieldArgument SourceField,
          ExecutionPolicy             Executor>
void prepare_particle_mesh_source_grid(
    const ParticleMeshPlan<Kernel, FftBackend, Interpolation>& plan,
    const PositionField&                                       positions,
    const SourceField&                                         sources,
    ParticleMeshWorkspace<Kernel, FftBackend, Interpolation>&  workspace,
    const Executor&                                            executor)
{
    const std::size_t worker_count = executor.concurrency();
    if (!workspace.supports(plan, worker_count))
    {
        throw std::invalid_argument("Particle-mesh workspace does not match the plan");
    }
    if (positions.size() != sources.size())
    {
        throw std::invalid_argument("Position and source counts must match");
    }

    const auto shape = plan.parameters().grid;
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

    auto& source_grid = workspace.source_grid();
    executor.for_each(source_grid.size(),
                      [&](std::size_t index, std::size_t worker)
                      {
                          static_cast<void>(worker);
                          double real_value = 0.0;
                          for (std::size_t private_worker = 0; private_worker < worker_count;
                               ++private_worker)
                          {
                              real_value += workspace.source_grid(private_worker).real(index);
                          }
                          source_grid.real(index)      = real_value;
                          source_grid.imaginary(index) = 0.0;
                      });
    plan.forward_plan().execute(source_grid);
}

[[nodiscard]] inline PeriodicCell::matrix_type strained_lattice(
    const PeriodicCell::matrix_type& lattice,
    std::size_t                      row,
    std::size_t                      column,
    double                           strain) noexcept
{
    auto result = lattice;
    for (std::size_t lattice_column = 0; lattice_column < 3; ++lattice_column)
    {
        result(row, lattice_column) += strain * lattice(column, lattice_column);
    }
    return result;
}

[[nodiscard]] inline TensorField<double, 3> cartesian_positions(
    const PeriodicCell& cell, const TensorField<double, 3>& fractional_positions)
{
    TensorField<double, 3> result(fractional_positions.size());
    for (std::size_t particle = 0; particle < fractional_positions.size(); ++particle)
    {
        PeriodicCell::vector_type fractional;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            fractional(axis) = fractional_positions(particle, axis);
        }
        const auto position = cell.fractional_to_cartesian(fractional);
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            result(particle, axis) = position(axis);
        }
    }
    return result;
}

}  // namespace detail

/**
 * @brief Evaluate an analytic periodic virial for a scalar pair-energy kernel.
 *
 * The kernel supplies the cell-strain contribution of each real-space and
 * reciprocal-space energy operator. The summation itself performs no cell
 * perturbations and accumulates the real-space, reciprocal, self, and zero-mode
 * terms directly. The reciprocal contribution uses one structure factor per
 * reciprocal vector, just like the direct reciprocal Ewald energy.
 *
 * @tparam Kernel Scalar Ewald kernel satisfying
 * ``AnalyticPeriodicVirialKernel``.
 * @param plan Prepared Ewald plan containing the cell and cutoffs.
 * @param positions Cartesian particle positions.
 * @param sources Scalar source values.
 * @param zero_mode_context Kernel-specific zero-mode data.
 * @param neighbors Duplicate-free real-space source candidates.
 * @param executor Parallel loop executor.
 * @return The virial with convention
 * ``W_ab = -dU/d epsilon_ab`` for ``A -> (I + epsilon) A``.
 */
template <class Kernel,
          detail::TensorFieldArgument PositionField,
          detail::TensorFieldArgument SourceField,
          class ZeroModeContext,
          RealSpaceNeighborList NeighborList,
          ExecutionPolicy       Executor>
    requires(detail::AnalyticPeriodicVirialKernel<Kernel> &&
             detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>() &&
             std::same_as<ZeroModeContext, typename Kernel::zero_mode_context_type>)
[[nodiscard]] Tensor<double, 3, 3> periodic_virial(const EwaldPlan<Kernel>& plan,
                                                   const PositionField&     positions,
                                                   const SourceField&       sources,
                                                   const ZeroModeContext&   zero_mode_context,
                                                   const NeighborList&      neighbors,
                                                   const Executor&          executor)
{
    if (positions.size() != sources.size() || neighbors.particle_count() != positions.size())
    {
        throw std::invalid_argument("Position, source, and neighbor counts must match");
    }

    const std::size_t         worker_count = executor.concurrency();
    TensorField<double, 3, 3> real_partials(worker_count);
    TensorField<double, 3, 3> reciprocal_partials(worker_count);

    executor.for_each(
        positions.size(),
        [&](std::size_t target, std::size_t worker)
        {
            auto partial = real_partials[worker];
            for (const std::size_t source : neighbors.neighbors(target))
            {
                PeriodicCell::vector_type displacement;
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    displacement(axis) = positions(target, axis) - positions(source, axis);
                }

                for_each_cached_real_space_vector(
                    plan.cell(),
                    displacement,
                    plan.real_space_translations(),
                    plan.real_space_cutoff(),
                    [&](const auto& image)
                    {
                        if (target == source && detail::is_zero_vector(image))
                        {
                            return;
                        }
                        const double scale          = 0.5 * sources(target) * sources(source);
                        const auto   operator_value = plan.kernel().real_space_virial(image);
                        for (std::size_t row = 0; row < 3; ++row)
                        {
                            for (std::size_t column = 0; column < 3; ++column)
                            {
                                partial(row, column) += scale * operator_value(row, column);
                            }
                        }
                    });
            }
        });

    const double inverse_volume = 1.0 / plan.cell().volume();
    executor.for_each(
        plan.reciprocal_vectors().size(),
        [&](std::size_t index, std::size_t worker)
        {
            double      structure_real = 0.0;
            double      structure_imag = 0.0;
            const auto& wavevector     = plan.reciprocal_vectors()[index];
            for (std::size_t particle = 0; particle < positions.size(); ++particle)
            {
                const double phase = detail::reciprocal_phase(wavevector, positions[particle]);
                structure_real += sources(particle) * std::cos(phase);
                structure_imag -= sources(particle) * std::sin(phase);
            }

            auto         partial = reciprocal_partials[worker];
            const double scale =
                0.5 * inverse_volume *
                (structure_real * structure_real + structure_imag * structure_imag);
            const auto operator_value = plan.kernel().reciprocal_space_virial(wavevector);
            for (std::size_t row = 0; row < 3; ++row)
            {
                for (std::size_t column = 0; column < 3; ++column)
                {
                    partial(row, column) += scale * operator_value(row, column);
                }
            }
        });

    Tensor<double, 3, 3> result;
    for (std::size_t worker = 0; worker < worker_count; ++worker)
    {
        const auto real_partial       = real_partials[worker];
        const auto reciprocal_partial = reciprocal_partials[worker];
        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                result(row, column) += real_partial(row, column) + reciprocal_partial(row, column);
            }
        }
    }

    double source_square_sum = 0.0;
    for (std::size_t particle = 0; particle < sources.size(); ++particle)
    {
        source_square_sum += sources(particle) * sources(particle);
    }
    const auto self_operator = plan.kernel().self_virial();
    const auto zero_operator = plan.kernel().zero_mode_virial(zero_mode_context);
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            result(row, column) +=
                -0.5 * source_square_sum * self_operator(row, column) + zero_operator(row, column);
        }
    }
    return result;
}

/** @brief Evaluate an analytic periodic virial for a multipole particle-mesh sum. */
template <std::size_t                 MultipoleOrder,
          MultipoleKernelConvention   Convention,
          HostFftBackend              FftBackend,
          MeshInterpolation           Interpolation,
          detail::TensorFieldArgument PositionField,
          detail::TensorFieldArgument SourceField,
          RealSpaceNeighborList       NeighborList,
          ExecutionPolicy             Executor>
    requires(MultipoleOrder > 0 &&
             detail::field_matches_tensor<PositionField, Tensor<double, 3>>() &&
             detail::field_matches_tensor<SourceField, detail::CartesianTensor<MultipoleOrder>>())
[[nodiscard]] Tensor<double, 3, 3> particle_mesh_periodic_virial(
    const ParticleMeshPlan<MultipoleKernel<MultipoleOrder, MultipoleOrder - 1, Convention>,
                           FftBackend,
                           Interpolation>& plan,
    double                                 real_space_cutoff,
    const PositionField&                   positions,
    const SourceField&                     sources,
    const MultipoleZeroModeContext&        zero_mode_context,
    ParticleMeshWorkspace<MultipoleKernel<MultipoleOrder, MultipoleOrder - 1, Convention>,
                          FftBackend,
                          Interpolation>&  workspace,
    const NeighborList&                    neighbors,
    const Executor&                        executor)
{
    using EnergyKernel   = MultipoleKernel<MultipoleOrder, MultipoleOrder - 1, Convention>;
    using GradientKernel = MultipoleKernel<MultipoleOrder, MultipoleOrder, Convention>;
    using source_type    = typename EnergyKernel::source_type;
    if (positions.size() != sources.size() || neighbors.particle_count() != positions.size())
    {
        throw std::invalid_argument("Position, source, and neighbor counts must match");
    }
    if (!workspace.supports(plan, executor.concurrency()))
    {
        throw std::invalid_argument("Particle-mesh workspace does not match the plan");
    }
    if (positions.empty())
    {
        return {};
    }

    const GradientKernel gradient_kernel(plan.kernel().alpha());
    const auto           real_space_translations =
        real_space_lattice_translations(plan.cell(), real_space_cutoff);
    const std::size_t         worker_count = executor.concurrency();
    TensorField<double, 3, 3> real_partials(worker_count);
    executor.for_each(
        positions.size(),
        [&](std::size_t target, std::size_t worker)
        {
            auto partial = real_partials[worker];
            for (const std::size_t source : neighbors.neighbors(target))
            {
                typename EnergyKernel::coordinate_type displacement;
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    displacement(axis) = positions(target, axis) - positions(source, axis);
                }
                for_each_cached_real_space_vector(
                    plan.cell(),
                    displacement,
                    real_space_translations,
                    real_space_cutoff,
                    [&](const auto& image)
                    {
                        if (target == source && detail::is_zero_vector(image))
                        {
                            return;
                        }
                        const auto gradient_operator = gradient_kernel.real_space(image);
                        const auto field_gradient    = contract(gradient_operator, sources[source]);
                        const auto force = multipole_force(sources[target], field_gradient);
                        for (std::size_t row = 0; row < 3; ++row)
                        {
                            for (std::size_t column = 0; column < 3; ++column)
                            {
                                partial(row, column) += 0.5 * force(row) * image(column);
                            }
                        }
                    });
            }
        });

    detail::prepare_particle_mesh_source_grid(plan, positions, sources, workspace, executor);
    const double              inverse_volume = 1.0 / plan.cell().volume();
    const auto                shape          = plan.parameters().grid;
    TensorField<double, 3, 3> reciprocal_partials(worker_count);
    executor.for_each(
        plan.point_count(),
        [&](std::size_t point, std::size_t worker)
        {
            if (!plan.mode_is_active(point))
            {
                return;
            }
            const auto frequency = detail::grid_frequency(
                shape, point / (shape.y * shape.z), (point / shape.z) % shape.y, point % shape.z);
            const auto wavevector = detail::integer_combination(
                plan.cell().reciprocal_lattice(), frequency.x, frequency.y, frequency.z);
            source_type structure_real;
            source_type structure_imaginary;
            for (std::size_t component = 0; component < source_type::size; ++component)
            {
                const std::size_t grid_index     = component * plan.point_count() + point;
                structure_real.data()[component] = workspace.source_grid().real(grid_index);
                structure_imaginary.data()[component] =
                    workspace.source_grid().imaginary(grid_index);
            }

            auto partial = reciprocal_partials[worker];
            for (std::size_t row = 0; row < 3; ++row)
            {
                for (std::size_t column = 0; column < 3; ++column)
                {
                    const auto operator_value =
                        plan.kernel().reciprocal_space_virial(wavevector, row, column);
                    const auto mode = detail::apply_reciprocal_operator(
                        plan.kernel(), operator_value, structure_real, structure_imaginary);
                    const double mode_energy =
                        multipole_energy(structure_real, mode.real) +
                        multipole_energy(structure_imaginary, mode.imaginary);
                    partial(row, column) +=
                        0.5 * inverse_volume * plan.reciprocal_correction(point) * mode_energy;
                }
            }
        });

    Tensor<double, 3, 3> result;
    for (std::size_t worker = 0; worker < worker_count; ++worker)
    {
        const auto real_partial       = real_partials[worker];
        const auto reciprocal_partial = reciprocal_partials[worker];
        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                result(row, column) += real_partial(row, column) + reciprocal_partial(row, column);
            }
        }
    }
    const auto zero_operator = plan.kernel().zero_mode_virial(zero_mode_context);
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            result(row, column) += zero_operator(row, column);
        }
    }
    return result;
}

/**
 * @brief Evaluate the analytic periodic virial for a Cartesian multipole field.
 *
 * The plan kernel must produce the field derivative that couples to the
 * source multipole energy: ``MultipoleKernel<M, M - 1>``. Real-space virials
 * use the next derivative, ``MultipoleKernel<M, M>``, to obtain the
 * translational force and multiply it by the periodic displacement. The
 * reciprocal path differentiates the complete volume-weighted operator for
 * each cell-strain component, so it does not require additional FFTs or
 * finite differences.
 *
 * @tparam MultipoleOrder Rank of each Cartesian source multipole.
 * @tparam Convention Multipole field sign convention.
 * @param plan Prepared multipole Ewald plan.
 * @param positions Cartesian particle positions.
 * @param sources Cartesian multipole sources.
 * @param zero_mode_context Boundary data for the multipole zero mode.
 * @param neighbors Duplicate-free real-space source candidates.
 * @param executor Parallel loop executor.
 * @return The virial with convention ``W_ab = -dU/d epsilon_ab``.
 */
template <std::size_t                 MultipoleOrder,
          MultipoleKernelConvention   Convention,
          detail::TensorFieldArgument PositionField,
          detail::TensorFieldArgument SourceField,
          class ZeroModeContext,
          RealSpaceNeighborList NeighborList,
          ExecutionPolicy       Executor>
    requires(MultipoleOrder > 0 &&
             detail::field_matches_tensor<PositionField, Tensor<double, 3>>() &&
             detail::field_matches_tensor<SourceField, detail::CartesianTensor<MultipoleOrder>>() &&
             std::same_as<ZeroModeContext, MultipoleZeroModeContext>)
[[nodiscard]] Tensor<double, 3, 3> periodic_virial(
    const EwaldPlan<MultipoleKernel<MultipoleOrder, MultipoleOrder - 1, Convention>>& plan,
    const PositionField&                                                              positions,
    const SourceField&                                                                sources,
    const ZeroModeContext& zero_mode_context,
    const NeighborList&    neighbors,
    const Executor&        executor)
{
    if (positions.size() != sources.size() || neighbors.particle_count() != positions.size())
    {
        throw std::invalid_argument("Position, source, and neighbor counts must match");
    }
    if (positions.empty())
    {
        return {};
    }

    using EnergyKernel   = MultipoleKernel<MultipoleOrder, MultipoleOrder - 1, Convention>;
    using GradientKernel = MultipoleKernel<MultipoleOrder, MultipoleOrder, Convention>;
    using source_type    = typename EnergyKernel::source_type;
    const GradientKernel gradient_kernel(plan.kernel().alpha());

    const std::size_t         worker_count = executor.concurrency();
    TensorField<double, 3, 3> real_partials(worker_count);
    TensorField<double, 3, 3> reciprocal_partials(worker_count);

    executor.for_each(
        positions.size(),
        [&](std::size_t target, std::size_t worker)
        {
            auto partial = real_partials[worker];
            for (const std::size_t source : neighbors.neighbors(target))
            {
                typename EnergyKernel::coordinate_type displacement;
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    displacement(axis) = positions(target, axis) - positions(source, axis);
                }

                for_each_cached_real_space_vector(
                    plan.cell(),
                    displacement,
                    plan.real_space_translations(),
                    plan.real_space_cutoff(),
                    [&](const auto& image)
                    {
                        if (target == source && detail::is_zero_vector(image))
                        {
                            return;
                        }
                        const auto gradient_operator = gradient_kernel.real_space(image);
                        const auto field_gradient    = contract(gradient_operator, sources[source]);
                        const auto force = multipole_force(sources[target], field_gradient);
                        for (std::size_t row = 0; row < 3; ++row)
                        {
                            for (std::size_t column = 0; column < 3; ++column)
                            {
                                partial(row, column) += 0.5 * force(row) * image(column);
                            }
                        }
                    });
            }
        });

    const auto   source_offsets = detail::logical_offsets<0, source_type::rank>(sources[0]);
    const double inverse_volume = 1.0 / plan.cell().volume();
    executor.for_each(
        plan.reciprocal_vectors().size(),
        [&](std::size_t index, std::size_t worker)
        {
            source_type structure_real;
            source_type structure_imaginary;
            const auto& wavevector = plan.reciprocal_vectors()[index];
            for (std::size_t particle = 0; particle < positions.size(); ++particle)
            {
                const double phase  = detail::reciprocal_phase(wavevector, positions[particle]);
                const double cosine = std::cos(phase);
                const double sine   = std::sin(phase);
                const auto   source = sources[particle];
                for (std::size_t component = 0; component < source_type::size; ++component)
                {
                    const double value = source.data()[source_offsets[component]];
                    structure_real.data()[component] += value * cosine;
                    structure_imaginary.data()[component] -= value * sine;
                }
            }

            auto partial = reciprocal_partials[worker];
            for (std::size_t row = 0; row < 3; ++row)
            {
                for (std::size_t column = 0; column < 3; ++column)
                {
                    const auto operator_value =
                        plan.kernel().reciprocal_space_virial(wavevector, row, column);
                    const auto mode = detail::apply_reciprocal_operator(
                        plan.kernel(), operator_value, structure_real, structure_imaginary);
                    const double mode_energy =
                        multipole_energy(structure_real, mode.real) +
                        multipole_energy(structure_imaginary, mode.imaginary);
                    partial(row, column) += 0.5 * inverse_volume * mode_energy;
                }
            }
        });

    Tensor<double, 3, 3> result;
    for (std::size_t worker = 0; worker < worker_count; ++worker)
    {
        const auto real_partial       = real_partials[worker];
        const auto reciprocal_partial = reciprocal_partials[worker];
        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                result(row, column) += real_partial(row, column) + reciprocal_partial(row, column);
            }
        }
    }

    const auto zero_operator = plan.kernel().zero_mode_virial(zero_mode_context);
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            result(row, column) += zero_operator(row, column);
        }
    }
    return result;
}

/**
 * @brief Evaluate an analytic periodic virial for a scalar particle-mesh sum.
 *
 * The mesh assignment coefficients depend only on fractional coordinates and
 * grid indices, so they are fixed under the cell strain. The reciprocal
 * derivative therefore uses the kernel's volume-weighted virial operator on
 * the FFT structure factor, including the mesh window correction.
 */
template <class Kernel,
          HostFftBackend              FftBackend,
          MeshInterpolation           Interpolation,
          detail::TensorFieldArgument PositionField,
          detail::TensorFieldArgument SourceField,
          RealSpaceNeighborList       NeighborList,
          ExecutionPolicy             Executor>
    requires(detail::AnalyticPeriodicVirialKernel<Kernel> &&
             detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] Tensor<double, 3, 3> particle_mesh_periodic_virial(
    const ParticleMeshPlan<Kernel, FftBackend, Interpolation>& plan,
    double                                                     real_space_cutoff,
    const PositionField&                                       positions,
    const SourceField&                                         sources,
    const typename Kernel::zero_mode_context_type&             zero_mode_context,
    ParticleMeshWorkspace<Kernel, FftBackend, Interpolation>&  workspace,
    const NeighborList&                                        neighbors,
    const Executor&                                            executor)
{
    if (positions.size() != sources.size() || neighbors.particle_count() != positions.size())
    {
        throw std::invalid_argument("Position, source, and neighbor counts must match");
    }
    if (!workspace.supports(plan, executor.concurrency()))
    {
        throw std::invalid_argument("Particle-mesh workspace does not match the plan");
    }

    const auto real_space_translations =
        real_space_lattice_translations(plan.cell(), real_space_cutoff);
    const std::size_t         worker_count = executor.concurrency();
    TensorField<double, 3, 3> real_partials(worker_count);
    executor.for_each(
        positions.size(),
        [&](std::size_t target, std::size_t worker)
        {
            auto partial = real_partials[worker];
            for (const std::size_t source : neighbors.neighbors(target))
            {
                PeriodicCell::vector_type displacement;
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    displacement(axis) = positions(target, axis) - positions(source, axis);
                }
                for_each_cached_real_space_vector(
                    plan.cell(),
                    displacement,
                    real_space_translations,
                    real_space_cutoff,
                    [&](const auto& image)
                    {
                        if (target == source && detail::is_zero_vector(image))
                        {
                            return;
                        }
                        const double scale          = 0.5 * sources(target) * sources(source);
                        const auto   operator_value = plan.kernel().real_space_virial(image);
                        for (std::size_t row = 0; row < 3; ++row)
                        {
                            for (std::size_t column = 0; column < 3; ++column)
                            {
                                partial(row, column) += scale * operator_value(row, column);
                            }
                        }
                    });
            }
        });

    detail::prepare_particle_mesh_source_grid(plan, positions, sources, workspace, executor);
    const double              inverse_volume = 1.0 / plan.cell().volume();
    TensorField<double, 3, 3> reciprocal_partials(worker_count);
    executor.for_each(
        plan.point_count(),
        [&](std::size_t point, std::size_t worker)
        {
            if (!plan.mode_is_active(point))
            {
                return;
            }
            const auto frequency = detail::grid_frequency(
                plan.parameters().grid,
                point / (plan.parameters().grid.y * plan.parameters().grid.z),
                (point / plan.parameters().grid.z) % plan.parameters().grid.y,
                point % plan.parameters().grid.z);
            const auto wavevector = detail::integer_combination(
                plan.cell().reciprocal_lattice(), frequency.x, frequency.y, frequency.z);
            const double structure_real      = workspace.source_grid().real(point);
            const double structure_imaginary = workspace.source_grid().imaginary(point);
            const double scale =
                0.5 * inverse_volume * plan.reciprocal_correction(point) *
                (structure_real * structure_real + structure_imaginary * structure_imaginary);
            auto       partial        = reciprocal_partials[worker];
            const auto operator_value = plan.kernel().reciprocal_space_virial(wavevector);
            for (std::size_t row = 0; row < 3; ++row)
            {
                for (std::size_t column = 0; column < 3; ++column)
                {
                    partial(row, column) += scale * operator_value(row, column);
                }
            }
        });

    Tensor<double, 3, 3> result;
    for (std::size_t worker = 0; worker < worker_count; ++worker)
    {
        const auto real_partial       = real_partials[worker];
        const auto reciprocal_partial = reciprocal_partials[worker];
        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                result(row, column) += real_partial(row, column) + reciprocal_partial(row, column);
            }
        }
    }
    double source_square_sum = 0.0;
    for (std::size_t particle = 0; particle < sources.size(); ++particle)
    {
        source_square_sum += sources(particle) * sources(particle);
    }
    const auto self_operator = plan.kernel().self_virial();
    const auto zero_operator = plan.kernel().zero_mode_virial(zero_mode_context);
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            result(row, column) +=
                -0.5 * source_square_sum * self_operator(row, column) + zero_operator(row, column);
        }
    }
    return result;
}

/**
 * @brief Evaluate a periodic virial by finite-differencing a total energy.
 *
 * The cell is deformed as ``A -> (I + epsilon) A`` while particle fractional
 * coordinates are held fixed. The returned convention is
 *
 * @f[
 * W_{ab} = -\left.\frac{\partial U}{\partial\epsilon_{ab}}\right|_{\epsilon=0}.
 * @f]
 *
 * The energy evaluator is called once for each positive and negative basis
 * strain. This generic implementation is intended as a correctness path and
 * as a reference for analytic implementations. It works with any total-energy
 * implementation, including mixed kernels and particle-mesh methods, provided
 * the evaluator rebuilds or updates its cell-dependent plan.
 *
 * @tparam PositionField Cartesian particle positions or a compatible view.
 * @tparam EnergyEvaluator Callable with signature ``double(cell, positions)``.
 * @param cell Reference periodic cell.
 * @param positions Cartesian particle positions in ``cell``.
 * @param evaluate_energy Total-energy evaluator for a cell and Cartesian positions.
 * @param strain_step Dimensionless central-difference step.
 * @return The full, generally nonsymmetrized, 3 x 3 virial tensor.
 * @throws std::invalid_argument If the strain step is not positive and finite.
 * @throws std::runtime_error If an energy evaluation is non-finite.
 *
 * The evaluator receives positions regenerated from the original fractional
 * coordinates for every strained cell. Holding the supplied Cartesian
 * positions fixed would calculate a different derivative and is not the
 * periodic-cell virial.
 */
template <detail::TensorFieldArgument     PositionField,
          detail::PeriodicEnergyEvaluator EnergyEvaluator>
    requires(detail::field_matches_tensor<PositionField, PeriodicCell::vector_type>())
[[nodiscard]] Tensor<double, 3, 3> periodic_virial_finite_difference(
    const PeriodicCell&    cell,
    const PositionField&   positions,
    const EnergyEvaluator& evaluate_energy,
    double                 strain_step = 1.0e-5)
{
    if (!std::isfinite(strain_step) || strain_step <= 0.0)
    {
        throw std::invalid_argument("Periodic-virial strain step must be positive and finite");
    }

    TensorField<double, 3> fractional_positions(positions.size());
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        PeriodicCell::vector_type cartesian;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            cartesian(axis) = positions(particle, axis);
        }
        const auto fractional = cell.cartesian_to_fractional(cartesian);
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            fractional_positions(particle, axis) = fractional(axis);
        }
    }

    Tensor<double, 3, 3> result;
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            const PeriodicCell positive_cell(
                detail::strained_lattice(cell.lattice(), row, column, strain_step));
            const PeriodicCell negative_cell(
                detail::strained_lattice(cell.lattice(), row, column, -strain_step));
            const auto positive_positions =
                detail::cartesian_positions(positive_cell, fractional_positions);
            const auto negative_positions =
                detail::cartesian_positions(negative_cell, fractional_positions);
            const double positive_energy = evaluate_energy(positive_cell, positive_positions);
            const double negative_energy = evaluate_energy(negative_cell, negative_positions);
            if (!std::isfinite(positive_energy) || !std::isfinite(negative_energy))
            {
                throw std::runtime_error(
                    "Periodic-virial energy evaluation returned a non-finite value");
            }
            result(row, column) = -(positive_energy - negative_energy) / (2.0 * strain_step);
        }
    }
    return result;
}

/**
 * @brief Evaluate the virial of a prepared particle-mesh Ewald calculation.
 *
 * The mesh reciprocal energy depends on the cell through both the reciprocal
 * wavevectors and the volume. Rather than substituting the direct reciprocal
 * operator, this routine evaluates the complete particle-mesh energy at the
 * positive and negative cell strains and differentiates that discrete energy.
 * Particle fractional coordinates are held fixed. The supplied plan and
 * workspace are reused; the plan is restored to ``cell`` before returning.
 *
 * This is a correctness path. It performs eighteen particle-mesh evaluations
 * and is therefore intended for validation and stress calculations, not for a
 * per-step production loop. An analytic mesh virial can be added later without
 * changing the energy or field APIs.
 *
 * @tparam EnergyContractions Callable object with
 * ``energy(source, field, scale) -> double``.
 * @tparam ZeroModeFactory Callable returning the kernel's zero-mode context for
 * a strained cell.
 * @param plan Prepared particle-mesh plan. Its cell is temporarily updated.
 * @param real_space_cutoff Real-space cutoff used by the complete sum.
 * @param positions Cartesian particle positions in ``plan.cell()``.
 * @param sources Tensor sources carried by the particles.
 * @param zero_mode_factory Creates zero-mode data for each strained cell.
 * @param workspace Caller-owned workspace compatible with ``plan``.
 * @param neighbors Real-space candidate list valid for the small strains.
 * @param executor Parallel executor for each particle-mesh evaluation.
 * @param contractions Energy contraction for one source and returned field.
 * @param strain_step Dimensionless central-difference step.
 * @return The virial with convention ``W_ab = -dU/d epsilon_ab``.
 */
template <detail::EwaldSummationKernel Kernel,
          HostFftBackend               FftBackend,
          MeshInterpolation            Interpolation,
          detail::TensorFieldArgument  PositionField,
          detail::TensorFieldArgument  SourceField,
          RealSpaceNeighborList        NeighborList,
          ExecutionPolicy              Executor,
          class EnergyContractions,
          class ZeroModeFactory>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] Tensor<double, 3, 3> particle_mesh_periodic_virial_finite_difference(
    ParticleMeshPlan<Kernel, FftBackend, Interpolation>&      plan,
    double                                                    real_space_cutoff,
    const PositionField&                                      positions,
    const SourceField&                                        sources,
    const ZeroModeFactory&                                    zero_mode_factory,
    ParticleMeshWorkspace<Kernel, FftBackend, Interpolation>& workspace,
    const NeighborList&                                       neighbors,
    const Executor&                                           executor,
    const EnergyContractions&                                 contractions,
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
        particle_mesh_ewald_sum_into(plan,
                                     real_space_cutoff,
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
            energy += contractions.energy(sources[particle], fields[particle], 0.5);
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

}  // namespace libewald
