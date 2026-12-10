#pragma once

/**
 * @file ewald/mesh/plan.hpp
 * @brief FFT-accelerated particle-mesh reciprocal Ewald summation.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <libewald/core/execution.hpp>
#include <libewald/core/lattice_vectors.hpp>
#include <libewald/core/periodic_cell.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/detail/execution_storage.hpp>
#include <libewald/ewald/mesh/fft.hpp>
#include <libewald/ewald/mesh/interpolation.hpp>
#include <libewald/ewald/summation/reciprocal_space.hpp>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace libewald
{
/** @brief Configuration for an FFT particle-mesh reciprocal sum. */
template <std::floating_point Real = double>
struct ParticleMeshParameters
{
    GridShape grid;                     ///< Mesh resolution in fractional coordinates.
    Real      reciprocal_space_cutoff;  ///< Spherical cutoff applied to FFT modes.
    Real      real_space_cutoff;        ///< Real-space truncation radius.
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
template <std::floating_point Real>
[[nodiscard]] inline GridShape minimum_particle_mesh_grid(
    const PeriodicCell<Real>& cell, std::type_identity_t<Real> reciprocal_space_cutoff)
{
    detail::validate_cutoff(reciprocal_space_cutoff);
    GridShape result{};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const auto& lattice = cell.lattice();
        const Real  lattice_vector_norm =
            std::hypot(lattice(0, axis), lattice(1, axis), lattice(2, axis));
        const auto required_frequency = detail::checked_floor(
            lattice_vector_norm * reciprocal_space_cutoff / (Real{2} * std::numbers::pi_v<Real>));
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
template <std::floating_point Real>
inline void validate_grid_covers_cutoff(const PeriodicCell<Real>&  cell,
                                        const GridShape&           shape,
                                        std::type_identity_t<Real> cutoff)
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

/** Visit active reciprocal modes once during preparation. Both statically typed
 * and runtime channel plans use the same cutoff and interpolation correction. */
template <class Real, class Interpolation, class Visitor>
std::vector<Real> prepare_mesh_modes(const PeriodicCell<Real>& cell,
                                     GridShape                 grid,
                                     Real                      cutoff,
                                     const Interpolation&      interpolation,
                                     Visitor                   visitor)
{
    validate_grid_covers_cutoff(cell, grid, cutoff);
    std::vector<Real> corrections(grid.point_count(), Real{0});
    for (std::size_t x = 0; x < grid.x; ++x)
        for (std::size_t y = 0; y < grid.y; ++y)
            for (std::size_t z = 0; z < grid.z; ++z)
            {
                const auto f = grid_frequency(grid, x, y, z);
                if (f.x == 0 && f.y == 0 && f.z == 0) continue;
                const auto k = integer_combination(cell.reciprocal_lattice(), f.x, f.y, f.z);
                if (vector_norm(k) > cutoff) continue;
                const auto window     = interpolation.fourier_window(f, grid);
                const Real correction = Real{1} / (window * window);
                if (!std::isfinite(window) || !std::isfinite(correction) || correction <= Real{0})
                    throw std::invalid_argument(
                        "Mesh interpolation window is not invertible at an active mode");
                const auto point   = grid_offset(grid, x, y, z);
                corrections[point] = correction;
                visitor(point, k);
            }
    return corrections;
}

}  // namespace detail

namespace detail
{
/** Shared preparation for single and multiple output channels. Geometry and
 * mode arrays reside in executor-accessible storage; no executor is retained. */
template <FftBackend        Backend,
          MeshInterpolation Interpolation,
          ExecutionPolicy   Executor,
          class... Kernels>
    requires FftBackendFor<Backend, Executor>
class MeshPlanData
{
    using Storage     = ExecutionStorage<Executor>;
    using KernelTuple = std::tuple<Kernels...>;
    using First       = std::tuple_element_t<0, KernelTuple>;
    template <class T>
    using Buffer    = typename Storage::template Buffer<T>;
    using Operators = std::tuple<Buffer<typename Kernels::reciprocal_space_operator_type>...>;

   public:
    using executor_type                            = Executor;
    using backend_type                             = Backend;
    using scalar_type                              = kernel_scalar_t<First>;
    using cell_type                                = PeriodicCell<scalar_type>;
    using source_type                              = typename First::source_type;
    using fft_plan_type                            = typename Backend::plan_type;
    static constexpr std::size_t channel_count     = sizeof...(Kernels);
    static constexpr std::size_t result_batch_size = (Kernels::result_type::size + ...);
    static_assert((std::same_as<source_type, typename Kernels::source_type> && ...));
    static_assert(
        (std::same_as<typename First::coordinate_type, typename Kernels::coordinate_type> && ...));
    static_assert(std::same_as<scalar_type, typename Backend::buffer_type::value_type>);
    static_assert(std::same_as<scalar_type, typename Interpolation::scalar_type>);

    MeshPlanData(cell_type                           cell,
                 ParticleMeshParameters<scalar_type> parameters,
                 Backend                             backend,
                 Interpolation                       interpolation,
                 const Executor&                     executor,
                 Kernels... kernels)
        : cell_(cell),
          parameters_(parameters),
          point_count_(parameters.grid.point_count()),
          kernels_(std::move(kernels)...),
          interpolation_(std::move(interpolation)),
          backend_(std::move(backend)),
          forward_(backend_.make_plan(
              parameters.grid, source_type::size, FftDirection::forward, executor)),
          backward_(backend_.make_plan(
              parameters.grid, result_batch_size, FftDirection::backward, executor))
    {
        update_cell(cell, executor);
    }

    /** @brief Rebuild geometry and reciprocal operators, retaining FFT plans.
     * Complete outstanding uses on other streams first. Preparation may allocate
     * and wait; evaluation never does. The mesh must still cover the cutoff.
     */
    void update_cell(cell_type cell, const Executor& executor)
    {
        validate(executor);
        validate_grid_covers_cutoff(cell, parameters_.grid, parameters_.reciprocal_space_cutoff);
        auto translations = real_space_lattice_translations(cell, parameters_.real_space_cutoff);
        std::tuple<std::vector<typename Kernels::reciprocal_space_operator_type>...> operators;
        std::apply([&](auto&... op) { (op.resize(point_count_), ...); }, operators);
        auto corrections = prepare_mesh_modes(
            cell,
            parameters_.grid,
            parameters_.reciprocal_space_cutoff,
            interpolation_,
            [&](std::size_t point, const auto& k)
            {
                [&]<std::size_t... I>(std::index_sequence<I...>)
                {
                    ((std::get<I>(operators)[point] = std::get<I>(kernels_).reciprocal_space(k)),
                     ...);
                }(std::index_sequence_for<Kernels...>{});
            });
        executor.synchronize();
        // Commit only after every allocation/upload succeeds.
        auto new_translations = Storage::upload(std::move(translations), executor);
        auto new_corrections  = Storage::upload(std::move(corrections), executor);
        auto new_operators    = std::apply(
            [&](auto&... op) { return Operators{Storage::upload(std::move(op), executor)...}; },
            operators);
        translations_ = std::move(new_translations);
        corrections_  = std::move(new_corrections);
        operators_    = std::move(new_operators);
        cell_         = std::move(cell);
    }
    /// @brief Check executor/device compatibility before submitting work.
    void validate(const Executor& executor) const
    {
        forward_.validate(executor);
        backward_.validate(executor);
        Storage::validate(translations_, executor);
        Storage::validate(corrections_, executor);
        std::apply([&](const auto&... op) { (Storage::validate(op, executor), ...); }, operators_);
    }
    [[nodiscard]] const cell_type&     cell() const noexcept { return cell_; }
    [[nodiscard]] const auto&          parameters() const noexcept { return parameters_; }
    [[nodiscard]] std::size_t          point_count() const noexcept { return point_count_; }
    [[nodiscard]] const Interpolation& interpolation() const noexcept { return interpolation_; }
    [[nodiscard]] const Backend&       fft_backend() const noexcept { return backend_; }
    [[nodiscard]] const fft_plan_type& forward_plan() const noexcept { return forward_; }
    [[nodiscard]] const fft_plan_type& backward_plan() const noexcept { return backward_; }
    [[nodiscard]] scalar_type          real_space_cutoff() const noexcept
    {
        return parameters_.real_space_cutoff;
    }
    [[nodiscard]] const auto& real_space_translations() const noexcept { return translations_; }
    /// @brief Corrections in executor memory; zero marks inactive modes, including k=0.
    [[nodiscard]] const scalar_type* correction_data() const noexcept
    {
        return corrections_.data();
    }
    [[nodiscard]] bool mode_is_active(std::size_t point) const noexcept
        requires HostExecutionPolicy<Executor>
    {
        return corrections_[point] != scalar_type{0};
    }
    [[nodiscard]] scalar_type reciprocal_correction(std::size_t point) const noexcept
        requires HostExecutionPolicy<Executor>
    {
        return corrections_[point];
    }
    template <std::size_t I>
    [[nodiscard]] const auto& channel_kernel() const noexcept
    {
        return std::get<I>(kernels_);
    }
    template <std::size_t I>
    [[nodiscard]] const auto* operator_data() const noexcept
    {
        return std::get<I>(operators_).data();
    }
    template <std::size_t I>
    [[nodiscard]] const auto& reciprocal_operator(std::size_t point) const noexcept
        requires HostExecutionPolicy<Executor>
    {
        return std::get<I>(operators_)[point];
    }
    template <std::size_t I>
    [[nodiscard]] static consteval std::size_t result_component_offset()
    {
        constexpr std::array<std::size_t, channel_count> sizes{Kernels::result_type::size...};
        std::size_t                                      offset = 0;
        for (std::size_t i = 0; i != I; ++i) offset += sizes[i];
        return offset;
    }

   private:
    cell_type                               cell_;
    ParticleMeshParameters<scalar_type>     parameters_;
    std::size_t                             point_count_;
    KernelTuple                             kernels_;
    Interpolation                           interpolation_;
    Backend                                 backend_;
    fft_plan_type                           forward_, backward_;
    Buffer<typename cell_type::vector_type> translations_;
    Buffer<scalar_type>                     corrections_;
    Operators                               operators_;
};

/** FFT buffers and scratch shared by compile-time and runtime plans. */
template <class Backend, class Executor>
class FftWorkspace
{
    using Storage = ExecutionStorage<Executor>;

   public:
    using buffer_type = typename Backend::buffer_type;
    FftWorkspace(const Backend&                     backend,
                 const typename Backend::plan_type& forward,
                 const typename Backend::plan_type& backward,
                 const Executor&                    executor)
        : source_(backend.make_buffer(forward.required_buffer_size(), executor)),
          result_(backend.make_buffer(backward.required_buffer_size(), executor)),
          scratch_(Storage::template allocate<std::byte>(
              std::max(forward.workspace_size(), backward.workspace_size()), executor))
    {
    }
    void validate(const Executor& executor) const
    {
        source_.validate(executor);
        result_.validate(executor);
        Storage::validate(scratch_, executor);
    }
    [[nodiscard]] bool supports(const typename Backend::plan_type& forward,
                                const typename Backend::plan_type& backward) const noexcept
    {
        return source_.size() == forward.required_buffer_size() &&
               result_.size() == backward.required_buffer_size() &&
               scratch_.size() >= std::max(forward.workspace_size(), backward.workspace_size());
    }
    [[nodiscard]] buffer_type&         source_grid() noexcept { return source_; }
    [[nodiscard]] buffer_type&         result_grid() noexcept { return result_; }
    [[nodiscard]] std::span<std::byte> fft_scratch() noexcept
    {
        return {scratch_.data(), scratch_.size()};
    }

   private:
    buffer_type                                  source_, result_;
    typename Storage::template Buffer<std::byte> scratch_;
};

/** Common workspace for single and multiple statically typed channels. */
template <class Plan>
class MeshWorkspace : public FftWorkspace<typename Plan::backend_type, typename Plan::executor_type>
{
    using Executor = typename Plan::executor_type;
    using Base     = FftWorkspace<typename Plan::backend_type, Executor>;

   public:
    MeshWorkspace(const Plan& plan, const Executor& executor)
        : Base(plan.fft_backend(), plan.forward_plan(), plan.backward_plan(), executor),
          shape_(plan.parameters().grid)
    {
        plan.validate(executor);
    }
    [[nodiscard]] bool supports(const Plan& plan, const Executor&) const noexcept
    {
        return shape_ == plan.parameters().grid &&
               Base::supports(plan.forward_plan(), plan.backward_plan());
    }
    void validate(const Plan& plan, const Executor& executor) const
    {
        if (!supports(plan, executor))
            throw std::invalid_argument("Particle-mesh workspace does not match the plan/executor");
        Base::validate(executor);
    }

   private:
    GridShape shape_;
};
}  // namespace detail

/** @brief Prepared single-field particle-mesh plan on the selected executor.
 * @tparam Kernel Analytical reciprocal kernel.
 * @tparam Backend FFT adapter compatible with Executor.
 * @tparam Interpolation Assignment and gather stencil policy.
 * @tparam Executor Selects geometry storage and task execution.
 * Preparation takes an explicit executor; no stream is retained. Evaluation is
 * asynchronous on CUDA. Plan, workspace and fields must outlive queued work.
 */
template <detail::ReciprocalSpaceSummationKernel Kernel,
          FftBackend                             Backend,
          MeshInterpolation                      Interpolation =
              TrilinearMeshInterpolation<detail::kernel_scalar_t<Kernel>>,
          ExecutionPolicy Executor = OpenMPExecutor>
class ParticleMeshPlan : public detail::MeshPlanData<Backend, Interpolation, Executor, Kernel>
{
    using Base = detail::MeshPlanData<Backend, Interpolation, Executor, Kernel>;

   public:
    using typename Base::cell_type;
    using typename Base::scalar_type;
    /// @brief Operator stored for each active reciprocal mode.
    using reciprocal_operator_type = typename Kernel::reciprocal_space_operator_type;
    /// @brief Prepare transforms and geometry using an explicit executor.
    ParticleMeshPlan(cell_type                           cell,
                     Kernel                              kernel,
                     ParticleMeshParameters<scalar_type> parameters,
                     Backend                             backend,
                     Interpolation                       interpolation,
                     const Executor&                     executor)
        : Base(cell,
               parameters,
               std::move(backend),
               std::move(interpolation),
               executor,
               std::move(kernel))
    {
    }
    /// @brief Borrow the analytical kernel.
    [[nodiscard]] const Kernel& kernel() const noexcept
    {
        return Base::template channel_kernel<0>();
    }
    /// @brief Inspect a cached reciprocal operator on the host.
    [[nodiscard]] const auto& reciprocal_operator(std::size_t point) const noexcept
        requires HostExecutionPolicy<Executor>
    {
        return Base::template reciprocal_operator<0>(point);
    }
};

/** @brief Caller-owned mesh and FFT scratch, prepared outside repeated evaluation. */
template <detail::ReciprocalSpaceSummationKernel Kernel,
          FftBackend                             Backend,
          MeshInterpolation                      Interpolation,
          ExecutionPolicy                        Executor = OpenMPExecutor>
class ParticleMeshWorkspace
    : public detail::MeshWorkspace<ParticleMeshPlan<Kernel, Backend, Interpolation, Executor>>
{
    using Base = detail::MeshWorkspace<ParticleMeshPlan<Kernel, Backend, Interpolation, Executor>>;

   public:
    using Base::Base;
};
/// @brief Infer workspace types from the prepared plan and executor.
template <class K, class B, class I, class E>
ParticleMeshWorkspace(const ParticleMeshPlan<K, B, I, E>&, const E&)
    -> ParticleMeshWorkspace<K, B, I, E>;

}  // namespace libewald
