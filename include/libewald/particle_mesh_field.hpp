#pragma once

/**
 * @file particle_mesh_field.hpp
 * @brief Batched particle-mesh fields with shared Fourier work.
 */

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/ewald_sum.hpp>
#include <libewald/fft.hpp>
#include <libewald/lattice_vectors.hpp>
#include <libewald/mesh_interpolation.hpp>
#include <libewald/neighbor_list.hpp>
#include <libewald/particle_mesh_sum.hpp>
#include <libewald/tensor_field.hpp>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace libewald
{
namespace detail
{
template <class First, class... Rest>
consteval bool same_source_type()
{
    return (std::same_as<typename First::source_type, typename Rest::source_type> && ...);
}

template <std::size_t Index, class... Kernels>
consteval std::size_t result_component_offset()
{
    constexpr std::array<std::size_t, sizeof...(Kernels)> sizes{Kernels::result_type::size...};
    std::size_t                                           offset = 0;
    for (std::size_t channel = 0; channel < Index; ++channel)
    {
        offset += sizes[channel];
    }
    return offset;
}
}  // namespace detail

/**
 * @brief Prepared mesh plan for several field channels sharing one source FFT.
 *
 * Each channel has its own analytical reciprocal operator and result tensor.
 * The forward transform is performed once. All result component grids are
 * transformed by one batched inverse plan.
 *
 * @tparam FftBackend Host FFT adapter.
 * @tparam Interpolation Particle assignment and interpolation policy.
 * @tparam Kernels Reciprocal Ewald kernels, one per output channel.
 */
template <HostFftBackend    FftBackend,
          MeshInterpolation Interpolation,
          detail::ReciprocalSpaceSummationKernel... Kernels>
    requires(sizeof...(Kernels) > 1)
class ParticleMeshFieldPlan
{
    using kernel_tuple = std::tuple<Kernels...>;
    using first_kernel = std::tuple_element_t<0, kernel_tuple>;

    static_assert(detail::same_source_type<first_kernel, Kernels...>(),
                  "All particle-mesh field channels must use the same source type");
    static_assert(
        (std::same_as<typename first_kernel::coordinate_type, typename Kernels::coordinate_type> &&
         ...),
        "All particle-mesh field channels must use the same coordinate type");

   public:
    /// @brief Common source tensor type accepted by every channel.
    using source_type = typename first_kernel::source_type;
    /// @brief Number of field channels in the plan.
    static constexpr std::size_t channel_count = sizeof...(Kernels);
    /// @brief Number of component grids in the batched inverse transform.
    static constexpr std::size_t result_batch_size =
        (std::size_t{0} + ... + Kernels::result_type::size);
    /// @brief FFT plan type supplied by the backend.
    using fft_plan_type = typename FftBackend::plan_type;
    /// @brief Per-channel operator storage indexed by flattened mesh mode.
    using reciprocal_operator_tuple =
        std::tuple<std::vector<typename Kernels::reciprocal_space_operator_type>...>;

    /** @brief Construct a multi-channel particle-mesh plan. */
    ParticleMeshFieldPlan(PeriodicCell           cell,
                          ParticleMeshParameters parameters,
                          FftBackend             fft_backend,
                          Interpolation          interpolation,
                          Kernels... kernels)
        : cell_(cell),
          parameters_(parameters),
          point_count_(parameters.grid.point_count()),
          kernels_(std::move(kernels)...),
          interpolation_(std::move(interpolation)),
          fft_backend_(std::move(fft_backend)),
          forward_plan_(
              fft_backend_.make_plan(parameters.grid, source_type::size, FftDirection::forward)),
          backward_plan_(
              fft_backend_.make_plan(parameters.grid, result_batch_size, FftDirection::backward))
    {
        rebuild_cell_dependent_data(cell_);
    }

    /** @brief Rebuild cell-dependent reciprocal operators. */
    void update_cell(PeriodicCell cell) { rebuild_cell_dependent_data(cell); }

    /// @brief Return the periodic cell.
    [[nodiscard]] const PeriodicCell& cell() const noexcept { return cell_; }
    /// @brief Return the mesh and reciprocal cutoff parameters.
    [[nodiscard]] const ParticleMeshParameters& parameters() const noexcept { return parameters_; }
    /// @brief Return the number of mesh points in one component grid.
    [[nodiscard]] std::size_t point_count() const noexcept { return point_count_; }
    /// @brief Return the particle interpolation policy.
    [[nodiscard]] const Interpolation& interpolation() const noexcept { return interpolation_; }
    /// @brief Return the FFT backend adapter.
    [[nodiscard]] const FftBackend& fft_backend() const noexcept { return fft_backend_; }
    /// @brief Return the shared forward FFT plan.
    [[nodiscard]] const fft_plan_type& forward_plan() const noexcept { return forward_plan_; }
    /// @brief Return the batched backward FFT plan.
    [[nodiscard]] const fft_plan_type& backward_plan() const noexcept { return backward_plan_; }

    /// @brief Return whether a flattened mesh mode is active.
    [[nodiscard]] bool mode_is_active(std::size_t point) const noexcept
    {
        return active_modes_[point];
    }
    /// @brief Return the squared assignment-window correction for a mode.
    [[nodiscard]] double reciprocal_correction(std::size_t point) const noexcept
    {
        return reciprocal_corrections_[point];
    }

    /// @brief Return channel ``Index``'s analytical kernel.
    template <std::size_t Index>
    [[nodiscard]] const auto& kernel() const noexcept
    {
        return std::get<Index>(kernels_);
    }
    /// @brief Return channel ``Index``'s operator at one flattened mode.
    template <std::size_t Index>
    [[nodiscard]] const auto& reciprocal_operator(std::size_t point) const noexcept
    {
        return std::get<Index>(reciprocal_operators_)[point];
    }
    /// @brief Return the first component-grid offset for channel ``Index``.
    template <std::size_t Index>
    [[nodiscard]] static consteval std::size_t result_component_offset() noexcept
    {
        return detail::result_component_offset<Index, Kernels...>();
    }

   private:
    void rebuild_cell_dependent_data(const PeriodicCell& cell)
    {
        detail::validate_grid_covers_cutoff(
            cell, parameters_.grid, parameters_.reciprocal_space_cutoff);
        std::vector<bool>         active_modes(point_count_, false);
        std::vector<double>       corrections(point_count_, 0.0);
        reciprocal_operator_tuple operators;
        [&]<std::size_t... Index>(std::index_sequence<Index...>)
        {
            (std::get<Index>(operators).resize(point_count_), ...);
        }(std::index_sequence_for<Kernels...>{});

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
                    const std::size_t point = detail::grid_offset(parameters_.grid, x, y, z);
                    [&]<std::size_t... Index>(std::index_sequence<Index...>)
                    {
                        ((std::get<Index>(operators)[point] =
                              std::get<Index>(kernels_).reciprocal_space(wavevector)),
                         ...);
                    }(std::index_sequence_for<Kernels...>{});
                    corrections[point]  = correction;
                    active_modes[point] = true;
                }
            }
        }
        cell_                   = cell;
        reciprocal_operators_   = std::move(operators);
        reciprocal_corrections_ = std::move(corrections);
        active_modes_           = std::move(active_modes);
    }

    PeriodicCell              cell_;
    ParticleMeshParameters    parameters_;
    std::size_t               point_count_;
    kernel_tuple              kernels_;
    reciprocal_operator_tuple reciprocal_operators_;
    std::vector<double>       reciprocal_corrections_;
    std::vector<bool>         active_modes_;
    Interpolation             interpolation_;
    FftBackend                fft_backend_;
    fft_plan_type             forward_plan_;
    fft_plan_type             backward_plan_;
};

/** @brief Caller-owned scratch storage for ``ParticleMeshFieldPlan``. */
template <HostFftBackend    FftBackend,
          MeshInterpolation Interpolation,
          detail::ReciprocalSpaceSummationKernel... Kernels>
    requires(sizeof...(Kernels) > 1)
class ParticleMeshFieldWorkspace
{
   public:
    /// @brief Complex buffer type supplied by the FFT backend.
    using buffer_type = typename FftBackend::buffer_type;

    /// @brief Allocate scratch grids compatible with ``plan``.
    explicit ParticleMeshFieldWorkspace(
        const ParticleMeshFieldPlan<FftBackend, Interpolation, Kernels...>& plan,
        std::size_t                                                         worker_count = 1)
        : shape_(plan.parameters().grid),
          source_grid_(plan.fft_backend().make_buffer(plan.forward_plan().required_buffer_size())),
          result_grid_(plan.fft_backend().make_buffer(plan.backward_plan().required_buffer_size()))
    {
        if (worker_count == 0)
        {
            throw std::invalid_argument("Particle-mesh field workspace requires a worker");
        }
        source_partials_.reserve(worker_count);
        for (std::size_t worker = 0; worker < worker_count; ++worker)
        {
            source_partials_.push_back(
                plan.fft_backend().make_buffer(plan.forward_plan().required_buffer_size()));
        }
    }

    /// @brief Return whether the workspace fits a plan and worker count.
    [[nodiscard]] bool supports(
        const ParticleMeshFieldPlan<FftBackend, Interpolation, Kernels...>& plan,
        std::size_t worker_count = 1) const noexcept
    {
        return shape_ == plan.parameters().grid &&
               source_grid_.size() == plan.forward_plan().required_buffer_size() &&
               result_grid_.size() == plan.backward_plan().required_buffer_size() &&
               worker_count > 0 && worker_count <= source_partials_.size();
    }
    /// @brief Borrow the merged source grid.
    [[nodiscard]] buffer_type& source_grid() noexcept { return source_grid_; }
    /// @brief Borrow one worker's private source grid.
    [[nodiscard]] buffer_type& source_grid(std::size_t worker) noexcept
    {
        return source_partials_[worker];
    }
    /// @brief Borrow the batched result grid.
    [[nodiscard]] buffer_type& result_grid() noexcept { return result_grid_; }

   private:
    GridShape                shape_{};
    buffer_type              source_grid_;
    std::vector<buffer_type> source_partials_;
    buffer_type              result_grid_;
};

template <HostFftBackend    FftBackend,
          MeshInterpolation Interpolation,
          detail::ReciprocalSpaceSummationKernel... Kernels>
/** @brief Tuple of caller-owned result views, one per field channel. */
using ParticleMeshFieldViews =
    std::tuple<detail::field_view_for_tensor_t<typename Kernels::result_type>...>;

/**
 * @brief Evaluate several reciprocal mesh fields with one forward and one batched inverse FFT.
 */
template <HostFftBackend    FftBackend,
          MeshInterpolation Interpolation,
          detail::ReciprocalSpaceSummationKernel... Kernels,
          detail::TensorFieldArgument PositionField,
          detail::TensorFieldArgument SourceField,
          ExecutionPolicy             Executor>
    requires(sizeof...(Kernels) > 1 &&
             detail::field_matches_tensor<
                 PositionField,
                 typename std::tuple_element_t<0, std::tuple<Kernels...>>::coordinate_type>() &&
             detail::field_matches_tensor<
                 SourceField,
                 typename std::tuple_element_t<0, std::tuple<Kernels...>>::source_type>())
void particle_mesh_reciprocal_field_sum_into(
    const ParticleMeshFieldPlan<FftBackend, Interpolation, Kernels...>& plan,
    const PositionField&                                                positions,
    const SourceField&                                                  sources,
    ParticleMeshFieldViews<FftBackend, Interpolation, Kernels...>       results,
    ParticleMeshFieldWorkspace<FftBackend, Interpolation, Kernels...>&  workspace,
    const Executor&                                                     executor)
{
    const std::size_t particle_count = positions.size();
    if (sources.size() != particle_count)
    {
        throw std::invalid_argument("Position and source counts must match");
    }
    const std::size_t worker_count = executor.concurrency();
    if (!workspace.supports(plan, worker_count))
    {
        throw std::invalid_argument("Particle-mesh field workspace does not match the plan");
    }
    const bool result_counts_match = [&]<std::size_t... Index>(std::index_sequence<Index...>)
    {
        return ((std::get<Index>(results).size() == particle_count) && ...);
    }(std::index_sequence_for<Kernels...>{});
    if (!result_counts_match)
    {
        throw std::invalid_argument("Position, source, and result counts must match");
    }

    auto& source_grid = workspace.source_grid();
    auto& result_grid = workspace.result_grid();
    result_grid.clear();

    executor.for_each(worker_count,
                      [&](std::size_t worker, std::size_t executor_worker)
                      {
                          static_cast<void>(executor_worker);
                          auto& private_grid = workspace.source_grid(worker);
                          private_grid.clear();
                          const std::size_t first_particle = particle_count * worker / worker_count;
                          const std::size_t last_particle =
                              particle_count * (worker + 1) / worker_count;
                          if (first_particle != last_particle)
                          {
                              scatter_to_mesh_range(plan.interpolation(),
                                                    plan.cell(),
                                                    plan.parameters().grid,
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
                          double value = 0.0;
                          for (std::size_t private_worker = 0; private_worker < worker_count;
                               ++private_worker)
                          {
                              value += workspace.source_grid(private_worker).real(index);
                          }
                          source_grid.real(index)      = value;
                          source_grid.imaginary(index) = 0.0;
                      });
    if (particle_count == 0)
    {
        return;
    }

    plan.forward_plan().execute(source_grid);
    const std::size_t point_count    = plan.point_count();
    const double      inverse_volume = 1.0 / plan.cell().volume();
    executor.for_each(
        point_count,
        [&](std::size_t point, std::size_t worker)
        {
            static_cast<void>(worker);
            if (!plan.mode_is_active(point))
            {
                return;
            }
            const auto source_type_size =
                std::tuple_element_t<0, std::tuple<Kernels...>>::source_type::size;
            using source_type =
                typename std::tuple_element_t<0, std::tuple<Kernels...>>::source_type;
            source_type structure_real;
            source_type structure_imaginary;
            for (std::size_t component = 0; component < source_type_size; ++component)
            {
                const std::size_t index               = component * point_count + point;
                structure_real.data()[component]      = source_grid.real(index);
                structure_imaginary.data()[component] = source_grid.imaginary(index);
            }
            [&]<std::size_t... Index>(std::index_sequence<Index...>)
            {
                ((
                     [&]
                     {
                         const auto mode = detail::apply_reciprocal_operator(
                             plan.template kernel<Index>(),
                             plan.template reciprocal_operator<Index>(point),
                             structure_real,
                             structure_imaginary);
                         constexpr std::size_t offset =
                             ParticleMeshFieldPlan<FftBackend, Interpolation, Kernels...>::
                                 template result_component_offset<Index>();
                         const double scale = inverse_volume * plan.reciprocal_correction(point);
                         for (std::size_t component = 0; component < Kernels::result_type::size;
                              ++component)
                         {
                             const std::size_t grid_index =
                                 (offset + component) * point_count + point;
                             result_grid.real(grid_index) = scale * mode.real.data()[component];
                             result_grid.imaginary(grid_index) =
                                 scale * mode.imaginary.data()[component];
                         }
                     }()),
                 ...);
            }(std::index_sequence_for<Kernels...>{});
        });
    plan.backward_plan().execute(result_grid);

    [&]<std::size_t... Index>(std::index_sequence<Index...>)
    {
        ((
             [&]
             {
                 using result_type =
                     typename std::tuple_element_t<Index, std::tuple<Kernels...>>::result_type;
                 const auto offsets =
                     detail::logical_offsets<0, result_type::rank>(std::get<Index>(results)[0]);
                 constexpr std::size_t grid_offset =
                     ParticleMeshFieldPlan<FftBackend, Interpolation, Kernels...>::
                         template result_component_offset<Index>();
                 executor.for_each(
                     particle_count,
                     [&](std::size_t particle, std::size_t executor_worker)
                     {
                         static_cast<void>(executor_worker);
                         auto result = std::get<Index>(results)[particle];
                         for (std::size_t component = 0; component < result_type::size; ++component)
                         {
                             result.data()[offsets[component]] = 0.0;
                         }
                         plan.interpolation().for_each_point(
                             plan.cell(),
                             plan.parameters().grid,
                             positions[particle],
                             [&](std::size_t point, double weight)
                             {
                                 for (std::size_t component = 0; component < result_type::size;
                                      ++component)
                                 {
                                     result.data()[offsets[component]] +=
                                         weight *
                                         result_grid.real((grid_offset + component) * point_count +
                                                          point);
                                 }
                             });
                     });
             }()),
         ...);
    }(std::index_sequence_for<Kernels...>{});
}

}  // namespace libewald

namespace libewald
{
/**
 * @brief Evaluate complete particle-mesh Ewald fields for all channels.
 *
 * The reciprocal contribution uses one shared source assignment and one
 * forward transform. Real-space, self, and zero-mode terms are then applied
 * independently for each channel because their analytical kernels may differ.
 */
template <HostFftBackend    FftBackend,
          MeshInterpolation Interpolation,
          detail::ReciprocalSpaceSummationKernel... Kernels,
          detail::TensorFieldArgument PositionField,
          detail::TensorFieldArgument SourceField,
          class ZeroModeContexts,
          RealSpaceNeighborList NeighborList,
          ExecutionPolicy       Executor>
    requires(sizeof...(Kernels) > 1 &&
             detail::field_matches_tensor<
                 PositionField,
                 typename std::tuple_element_t<0, std::tuple<Kernels...>>::coordinate_type>() &&
             detail::field_matches_tensor<
                 SourceField,
                 typename std::tuple_element_t<0, std::tuple<Kernels...>>::source_type>())
void particle_mesh_field_sum_into_with_translations(
    const ParticleMeshFieldPlan<FftBackend, Interpolation, Kernels...>& plan,
    double                                                              real_space_cutoff,
    const std::vector<PeriodicCell::vector_type>&                       real_space_translations,
    const PositionField&                                                positions,
    const SourceField&                                                  sources,
    ParticleMeshFieldViews<FftBackend, Interpolation, Kernels...>       results,
    const ZeroModeContexts&                                             zero_mode_contexts,
    ParticleMeshFieldWorkspace<FftBackend, Interpolation, Kernels...>&  workspace,
    const NeighborList&                                                 neighbors,
    const Executor&                                                     executor)
{
    detail::validate_cutoff(real_space_cutoff);
    if (neighbors.particle_count() != positions.size())
    {
        throw std::invalid_argument("Neighbor-list and field particle counts must match");
    }
    particle_mesh_reciprocal_field_sum_into(plan, positions, sources, results, workspace, executor);
    [&]<std::size_t... Index>(std::index_sequence<Index...>)
    {
        (
            [&]
            {
                detail::validate_ewald_fields<
                    typename std::tuple_element_t<Index, std::tuple<Kernels...>>>(
                    positions, sources, std::get<Index>(results));
                detail::accumulate_real_space(plan.cell(),
                                              plan.template kernel<Index>(),
                                              real_space_cutoff,
                                              real_space_translations,
                                              positions,
                                              sources,
                                              neighbors,
                                              std::get<Index>(results),
                                              executor);
                detail::accumulate_self_and_zero(plan.template kernel<Index>(),
                                                 sources,
                                                 std::get<Index>(results),
                                                 std::get<Index>(zero_mode_contexts),
                                                 executor);
            }(),
            ...);
    }(std::index_sequence_for<Kernels...>{});
}

/** @brief Complete multi-channel particle-mesh Ewald evaluation. */
template <HostFftBackend    FftBackend,
          MeshInterpolation Interpolation,
          detail::ReciprocalSpaceSummationKernel... Kernels,
          detail::TensorFieldArgument PositionField,
          detail::TensorFieldArgument SourceField,
          class ZeroModeContexts,
          RealSpaceNeighborList NeighborList,
          ExecutionPolicy       Executor>
    requires(sizeof...(Kernels) > 1 &&
             detail::field_matches_tensor<
                 PositionField,
                 typename std::tuple_element_t<0, std::tuple<Kernels...>>::coordinate_type>() &&
             detail::field_matches_tensor<
                 SourceField,
                 typename std::tuple_element_t<0, std::tuple<Kernels...>>::source_type>())
void particle_mesh_field_sum_into(
    const ParticleMeshFieldPlan<FftBackend, Interpolation, Kernels...>& plan,
    double                                                              real_space_cutoff,
    const PositionField&                                                positions,
    const SourceField&                                                  sources,
    ParticleMeshFieldViews<FftBackend, Interpolation, Kernels...>       results,
    const ZeroModeContexts&                                             zero_mode_contexts,
    ParticleMeshFieldWorkspace<FftBackend, Interpolation, Kernels...>&  workspace,
    const NeighborList&                                                 neighbors,
    const Executor&                                                     executor)
{
    const auto translations = real_space_lattice_translations(plan.cell(), real_space_cutoff);
    particle_mesh_field_sum_into_with_translations(plan,
                                                   real_space_cutoff,
                                                   translations,
                                                   positions,
                                                   sources,
                                                   results,
                                                   zero_mode_contexts,
                                                   workspace,
                                                   neighbors,
                                                   executor);
}

}  // namespace libewald
