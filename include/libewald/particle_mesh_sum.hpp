#pragma once

/**
 * @file particle_mesh_sum.hpp
 * @brief FFT-accelerated particle-mesh reciprocal Ewald summation.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <libewald/execution.hpp>
#include <libewald/fft.hpp>
#include <libewald/lattice_vectors.hpp>
#include <libewald/mesh_interpolation.hpp>
#include <libewald/periodic_cell.hpp>
#include <libewald/reciprocal_space_sum.hpp>
#include <libewald/tensor_field.hpp>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace libewald
{
/** @brief Configuration for an FFT particle-mesh reciprocal sum. */
struct ParticleMeshParameters
{
    GridShape grid;                     ///< Mesh resolution in fractional coordinates.
    double    reciprocal_space_cutoff;  ///< Spherical cutoff applied to FFT modes.
};

/**
 * @brief Return the smallest Nyquist-safe mesh for a reciprocal cutoff.
 * @param cell Periodic simulation cell.
 * @param reciprocal_space_cutoff Positive reciprocal-space cutoff.
 * @return Mesh extents that can represent every retained reciprocal mode
 *         without aliasing.
 * @throws std::invalid_argument If the cutoff is not positive and finite.
 * @throws std::length_error If a required mesh extent cannot be represented.
 *
 * The returned extents use the conservative per-axis bound
 * ``|n_i| <= |a_i| cutoff / (2 pi)``, where ``a_i`` is a real-space lattice
 * vector. They are the minimum odd extents satisfying the bound, except that
 * an extent of two is returned when only the zero frequency is required.
 * Production calculations should generally use a larger mesh to reduce
 * interpolation and reciprocal-space truncation error.
 */
[[nodiscard]] inline GridShape minimum_particle_mesh_grid(const PeriodicCell& cell,
                                                          double reciprocal_space_cutoff)
{
    detail::validate_cutoff(reciprocal_space_cutoff);
    GridShape result{};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const auto&  lattice = cell.lattice();
        const double lattice_vector_norm =
            std::hypot(lattice(0, axis), lattice(1, axis), lattice(2, axis));
        const auto required_frequency = detail::checked_floor(
            lattice_vector_norm * reciprocal_space_cutoff / (2.0 * std::numbers::pi));
        const auto maximum_extent = std::numeric_limits<std::size_t>::max();
        if (required_frequency < 0 || static_cast<std::uintmax_t>(required_frequency) >
                                          (static_cast<std::uintmax_t>(maximum_extent) - 1U) / 2U)
        {
            throw std::length_error("Required FFT grid extent exceeds size_t");
        }
        const std::size_t extent         = 2U * static_cast<std::size_t>(required_frequency) + 1U;
        const std::size_t minimum_extent = 2U;
        if (axis == 0)
        {
            result.x = std::max(extent, minimum_extent);
        }
        else if (axis == 1)
        {
            result.y = std::max(extent, minimum_extent);
        }
        else
        {
            result.z = std::max(extent, minimum_extent);
        }
    }
    return result;
}

namespace detail
{
inline void validate_grid_covers_cutoff(const PeriodicCell& cell,
                                        const GridShape&    shape,
                                        double              cutoff)
{
    const auto minimum_grid = minimum_particle_mesh_grid(cell, cutoff);
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        if (grid_extent(shape, axis) < grid_extent(minimum_grid, axis))
        {
            throw std::invalid_argument("FFT grid is too small for the reciprocal cutoff");
        }
    }
}

}  // namespace detail

/**
 * @brief Prepared FFT particle-mesh plan for one cell and analytical kernel.
 * @tparam Kernel Kernel accepted by the direct reciprocal-space evaluator.
 * @tparam FftBackend Adapter satisfying ``HostFftBackend``.
 * @tparam Interpolation Particle assignment and interpolation policy.
 *
 * The plan precomputes the reciprocal operator at every active FFT mode and
 * owns reusable forward and backward transform plans supplied by the backend.
 * The zero mode is inactive; it remains a separate kernel contribution exactly
 * as in the direct Ewald path.
 */
template <detail::ReciprocalSpaceSummationKernel Kernel,
          HostFftBackend                         FftBackend,
          MeshInterpolation                      Interpolation = TrilinearMeshInterpolation>
class ParticleMeshPlan
{
   public:
    /** @brief Kernel operator stored for each active reciprocal mode. */
    using reciprocal_operator_type = typename Kernel::reciprocal_space_operator_type;
    /** @brief Transform-plan type supplied by the backend. */
    using fft_plan_type = typename FftBackend::plan_type;

    /**
     * @brief Prepare reciprocal operators and forward and backward FFT plans.
     * @param cell Periodic simulation cell.
     * @param kernel Analytical Ewald kernel.
     * @param parameters Grid dimensions and reciprocal cutoff.
     * @param fft_backend Transform backend adapter.
     * @param interpolation Particle-mesh interpolation policy.
     * @throws std::invalid_argument If the cutoff is invalid, the grid cannot
     * represent every retained reciprocal mode without aliasing, or the
     * interpolation window cannot be inverted at an active mode.
     */
    ParticleMeshPlan(PeriodicCell           cell,
                     Kernel                 kernel,
                     ParticleMeshParameters parameters,
                     FftBackend             fft_backend,
                     Interpolation          interpolation = {})
        : cell_(cell),
          kernel_(std::move(kernel)),
          parameters_(parameters),
          point_count_(parameters.grid.point_count()),
          interpolation_(std::move(interpolation)),
          fft_backend_(std::move(fft_backend)),
          forward_plan_(fft_backend_.make_plan(
              parameters.grid, Kernel::source_type::size, FftDirection::forward)),
          backward_plan_(fft_backend_.make_plan(
              parameters.grid, Kernel::result_type::size, FftDirection::backward))
    {
        rebuild_cell_dependent_data(cell_);
    }

    /**
     * @brief Replace the periodic cell and rebuild cell-dependent operators.
     * @param cell New periodic simulation cell.
     *
     * The FFT plans, mesh shape, interpolation policy, and workspace buffers
     * remain valid. Only reciprocal wavevectors and their analytical operators
     * are regenerated.
     */
    void update_cell(PeriodicCell cell) { rebuild_cell_dependent_data(cell); }

    /** @brief Return the periodic simulation cell. */
    [[nodiscard]] const PeriodicCell& cell() const noexcept { return cell_; }
    /** @brief Return the analytical Ewald kernel. */
    [[nodiscard]] const Kernel& kernel() const noexcept { return kernel_; }
    /** @brief Return the grid dimensions and reciprocal cutoff. */
    [[nodiscard]] const ParticleMeshParameters& parameters() const noexcept { return parameters_; }
    /** @brief Return the number of grid points in one component grid. */
    [[nodiscard]] std::size_t point_count() const noexcept { return point_count_; }

    /** @brief Return whether a flattened grid mode is nonzero and inside the cutoff. */
    [[nodiscard]] bool mode_is_active(std::size_t point) const noexcept
    {
        return active_modes_[point];
    }

    /** @brief Return the precomputed kernel operator for a flattened grid mode. */
    [[nodiscard]] const reciprocal_operator_type& reciprocal_operator(
        std::size_t point) const noexcept
    {
        return reciprocal_operators_[point];
    }

    /** @brief Return the two-sided assignment-window correction for a mesh mode. */
    [[nodiscard]] double reciprocal_correction(std::size_t point) const noexcept
    {
        return reciprocal_corrections_[point];
    }

    /** @brief Return the particle-mesh interpolation policy. */
    [[nodiscard]] const Interpolation& interpolation() const noexcept { return interpolation_; }

    /** @brief Return the transform backend adapter. */
    [[nodiscard]] const FftBackend& fft_backend() const noexcept { return fft_backend_; }
    /** @brief Return the batched source-grid forward plan. */
    [[nodiscard]] const fft_plan_type& forward_plan() const noexcept { return forward_plan_; }
    /** @brief Return the batched result-grid backward plan. */
    [[nodiscard]] const fft_plan_type& backward_plan() const noexcept { return backward_plan_; }

   private:
    void rebuild_cell_dependent_data(const PeriodicCell& cell)
    {
        detail::validate_grid_covers_cutoff(
            cell, parameters_.grid, parameters_.reciprocal_space_cutoff);

        std::vector<reciprocal_operator_type> reciprocal_operators(point_count_);
        std::vector<double>                   reciprocal_corrections(point_count_);
        std::vector<bool>                     active_modes(point_count_, false);
        for (std::size_t x = 0; x < parameters_.grid.x; ++x)
        {
            for (std::size_t y = 0; y < parameters_.grid.y; ++y)
            {
                for (std::size_t z = 0; z < parameters_.grid.z; ++z)
                {
                    const GridFrequency frequency =
                        detail::grid_frequency(parameters_.grid, x, y, z);
                    if (frequency.x == 0 && frequency.y == 0 && frequency.z == 0)
                    {
                        continue;
                    }

                    const auto wavevector = detail::integer_combination(
                        cell.reciprocal_lattice(), frequency.x, frequency.y, frequency.z);
                    if (detail::vector_norm(wavevector) > parameters_.reciprocal_space_cutoff)
                    {
                        continue;
                    }

                    const double window =
                        interpolation_.fourier_window(frequency, parameters_.grid);
                    const double correction = 1.0 / (window * window);
                    if (!std::isfinite(window) || !std::isfinite(correction) || correction <= 0.0)
                    {
                        throw std::invalid_argument(
                            "Mesh interpolation window is not invertible at an active mode");
                    }

                    const std::size_t point       = detail::grid_offset(parameters_.grid, x, y, z);
                    reciprocal_operators[point]   = kernel_.reciprocal_space(wavevector);
                    reciprocal_corrections[point] = correction;
                    active_modes[point]           = true;
                }
            }
        }
        cell_                   = cell;
        reciprocal_operators_   = std::move(reciprocal_operators);
        reciprocal_corrections_ = std::move(reciprocal_corrections);
        active_modes_           = std::move(active_modes);
    }

    PeriodicCell                          cell_;
    Kernel                                kernel_;
    ParticleMeshParameters                parameters_;
    std::size_t                           point_count_;
    std::vector<reciprocal_operator_type> reciprocal_operators_;
    std::vector<double>                   reciprocal_corrections_;
    std::vector<bool>                     active_modes_;
    Interpolation                         interpolation_;
    FftBackend                            fft_backend_;
    fft_plan_type                         forward_plan_;
    fft_plan_type                         backward_plan_;
};

/**
 * @brief Caller-owned FFT grids for repeated particle-mesh evaluations.
 * @tparam Kernel Kernel used by the associated ``ParticleMeshPlan``.
 * @tparam FftBackend Transform backend used by the plan.
 * @tparam Interpolation Particle assignment and interpolation policy.
 */
template <detail::ReciprocalSpaceSummationKernel Kernel,
          HostFftBackend                         FftBackend,
          MeshInterpolation                      Interpolation>
class ParticleMeshWorkspace
{
   public:
    /** @brief Complex-buffer type supplied by the backend. */
    using buffer_type = typename FftBackend::buffer_type;

    /**
     * @brief Allocate source and result grids compatible with ``plan``.
     * @param plan Particle-mesh plan whose grid and FFT backend are used.
     * @param worker_count Number of independent scatter buffers to prepare.
     * Use the executor's concurrency for a parallel evaluation.
     */
    explicit ParticleMeshWorkspace(const ParticleMeshPlan<Kernel, FftBackend, Interpolation>& plan,
                                   std::size_t worker_count = 1)
        : shape_(plan.parameters().grid),
          source_grid_(plan.fft_backend().make_buffer(plan.forward_plan().required_buffer_size())),
          result_grid_(plan.fft_backend().make_buffer(plan.backward_plan().required_buffer_size()))
    {
        if (worker_count == 0)
        {
            throw std::invalid_argument("Particle-mesh workspace requires at least one worker");
        }
        source_partials_.reserve(worker_count);
        for (std::size_t worker = 0; worker < worker_count; ++worker)
        {
            source_partials_.push_back(
                plan.fft_backend().make_buffer(plan.forward_plan().required_buffer_size()));
        }
    }

    /**
     * @brief Return whether the workspace and worker capacity match ``plan``.
     * @param plan Particle-mesh plan that will consume the workspace.
     * @param worker_count Number of executor workers needed by the evaluation.
     */
    [[nodiscard]] bool supports(const ParticleMeshPlan<Kernel, FftBackend, Interpolation>& plan,
                                std::size_t worker_count = 1) const noexcept
    {
        return shape_ == plan.parameters().grid &&
               source_grid_.size() == plan.forward_plan().required_buffer_size() &&
               result_grid_.size() == plan.backward_plan().required_buffer_size() &&
               worker_count > 0 && worker_count <= source_partials_.size();
    }

    /** @brief Borrow the batched source grid. */
    [[nodiscard]] buffer_type& source_grid() noexcept { return source_grid_; }
    /** @brief Borrow one worker's private source grid. */
    [[nodiscard]] buffer_type& source_grid(std::size_t worker) noexcept
    {
        return source_partials_[worker];
    }
    /** @brief Borrow the batched result grid. */
    [[nodiscard]] buffer_type& result_grid() noexcept { return result_grid_; }

   private:
    GridShape                shape_;
    buffer_type              source_grid_;
    std::vector<buffer_type> source_partials_;
    buffer_type              result_grid_;
};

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
          ExecutionPolicy                        Executor = SerialExecutor>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
void particle_mesh_reciprocal_sum_into(
    const ParticleMeshPlan<Kernel, FftBackend, Interpolation>&                    plan,
    const PositionField&                                                         positions,
    const SourceField&                                                           sources,
    detail::field_view_for_tensor_t<typename Kernel::result_type>                results,
    ParticleMeshWorkspace<Kernel, FftBackend, Interpolation>&                    workspace,
    const Executor&                                                              executor = Executor{})
// clang-format on
{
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
                          double real_value = 0.0;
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
    const double inverse_volume = 1.0 / plan.cell().volume();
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

            const auto   mode  = detail::apply_reciprocal_operator(plan.kernel(),
                                                                   plan.reciprocal_operator(point),
                                                                   structure_real,
                                                                   structure_imaginary);
            const double scale = inverse_volume * plan.reciprocal_correction(point);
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

/** @brief Allocating convenience wrapper for ``particle_mesh_reciprocal_sum_into``. */
// clang-format currently produces an unreadable constrained function signature.
// clang-format off
template <detail::ReciprocalSpaceSummationKernel Kernel,
          HostFftBackend                         FftBackend,
          MeshInterpolation                      Interpolation,
          detail::TensorFieldArgument            PositionField,
          detail::TensorFieldArgument            SourceField>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto particle_mesh_reciprocal_sum(
    const ParticleMeshPlan<Kernel, FftBackend, Interpolation>& plan,
    const PositionField&                                      positions,
    const SourceField&                                        sources)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
// clang-format on
{
    detail::field_for_tensor_t<typename Kernel::result_type> results(positions.size());
    ParticleMeshWorkspace                                    workspace(plan);
    particle_mesh_reciprocal_sum_into(plan, positions, sources, results.view(), workspace);
    return results;
}

}  // namespace libewald
