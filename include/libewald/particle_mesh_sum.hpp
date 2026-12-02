#pragma once

/**
 * @file particle_mesh_sum.hpp
 * @brief FFT-accelerated particle-mesh reciprocal Ewald summation.
 */

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <libewald/fft.hpp>
#include <libewald/lattice_vectors.hpp>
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

namespace detail
{
struct LinearGridStencil
{
    std::array<std::array<std::size_t, 2>, 3> indices{};
    std::array<std::array<double, 2>, 3>      weights{};
};

inline std::size_t grid_extent(const GridShape& shape, std::size_t axis) noexcept
{
    if (axis == 0)
    {
        return shape.x;
    }
    if (axis == 1)
    {
        return shape.y;
    }
    return shape.z;
}

inline std::size_t grid_offset(const GridShape& shape,
                               std::size_t      x,
                               std::size_t      y,
                               std::size_t      z) noexcept
{
    return (x * shape.y + y) * shape.z + z;
}

inline std::int64_t signed_grid_frequency(std::size_t index, std::size_t extent) noexcept
{
    const std::size_t positive_limit = (extent - 1) / 2;
    if (index <= positive_limit)
    {
        return static_cast<std::int64_t>(index);
    }
    return static_cast<std::int64_t>(index) - static_cast<std::int64_t>(extent);
}

template <TensorArgument Position>
inline LinearGridStencil linear_grid_stencil(const PeriodicCell& cell,
                                             const Position&     position,
                                             const GridShape&    shape)
{
    PeriodicCell::vector_type fractional;
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            fractional(row) += cell.inverse_lattice()(row, column) * position(column);
        }
    }

    LinearGridStencil     stencil;
    const std::size_t     extents[3]{shape.x, shape.y, shape.z};
    constexpr std::size_t lower = 0;
    constexpr std::size_t upper = 1;

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        // Wrap into the primary fractional cell before locating the two
        // neighboring grid points along this axis.
        fractional(axis) -= std::floor(fractional(axis));
        const double scaled = fractional(axis) * static_cast<double>(extents[axis]);
        const double base   = std::floor(scaled);
        auto         index  = static_cast<std::size_t>(base);
        double       offset = scaled - base;

        // Rounding can map a value immediately below one onto the upper cell
        // boundary. Treat it as the periodic grid point at index zero.
        if (index == extents[axis])
        {
            index  = 0;
            offset = 0.0;
        }
        stencil.indices[axis][lower] = index;
        stencil.indices[axis][upper] = (index + 1) % extents[axis];
        stencil.weights[axis][lower] = 1.0 - offset;
        stencil.weights[axis][upper] = offset;
    }
    return stencil;
}

template <class Callback>
void for_each_stencil_point(const GridShape&         shape,
                            const LinearGridStencil& stencil,
                            const Callback&          callback)
{
    for (std::size_t x = 0; x < 2; ++x)
    {
        for (std::size_t y = 0; y < 2; ++y)
        {
            for (std::size_t z = 0; z < 2; ++z)
            {
                const double weight =
                    stencil.weights[0][x] * stencil.weights[1][y] * stencil.weights[2][z];
                const std::size_t point = grid_offset(
                    shape, stencil.indices[0][x], stencil.indices[1][y], stencil.indices[2][z]);
                callback(point, weight);
            }
        }
    }
}

inline void validate_grid_covers_cutoff(const PeriodicCell& cell,
                                        const GridShape&    shape,
                                        double              cutoff)
{
    validate_cutoff(cutoff);
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const auto&  lattice = cell.lattice();
        const double lattice_vector_norm =
            std::hypot(lattice(0, axis), lattice(1, axis), lattice(2, axis));
        const auto required_frequency =
            checked_floor(lattice_vector_norm * cutoff / (2.0 * std::numbers::pi));
        const std::size_t available_frequency = (grid_extent(shape, axis) - 1) / 2;
        if (required_frequency > static_cast<std::int64_t>(available_frequency))
        {
            throw std::invalid_argument("FFT grid is too small for the reciprocal cutoff");
        }
    }
}

}  // namespace detail

/**
 * @brief Immutable FFT particle-mesh plan for one cell and analytical kernel.
 * @tparam Kernel Kernel accepted by the direct reciprocal-space evaluator.
 * @tparam FftBackend Adapter satisfying ``HostFftBackend``.
 *
 * The plan precomputes the reciprocal operator at every active FFT mode and
 * owns reusable forward and backward transform plans supplied by the backend.
 * The zero mode is inactive; it remains a separate kernel contribution exactly
 * as in the direct Ewald path.
 */
template <detail::ReciprocalSpaceSummationKernel Kernel, HostFftBackend FftBackend>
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
     * @throws std::invalid_argument If the cutoff is invalid or the grid cannot
     * represent every retained reciprocal mode without aliasing.
     */
    ParticleMeshPlan(PeriodicCell           cell,
                     Kernel                 kernel,
                     ParticleMeshParameters parameters,
                     FftBackend             fft_backend)
        : cell_(cell),
          kernel_(std::move(kernel)),
          parameters_(parameters),
          point_count_(parameters.grid.point_count()),
          reciprocal_operators_(point_count_),
          active_modes_(point_count_, false),
          fft_backend_(std::move(fft_backend)),
          forward_plan_(fft_backend_.make_plan(
              parameters.grid, Kernel::source_type::size, FftDirection::forward)),
          backward_plan_(fft_backend_.make_plan(
              parameters.grid, Kernel::result_type::size, FftDirection::backward))
    {
        detail::validate_grid_covers_cutoff(
            cell_, parameters_.grid, parameters_.reciprocal_space_cutoff);

        for (std::size_t x = 0; x < parameters_.grid.x; ++x)
        {
            for (std::size_t y = 0; y < parameters_.grid.y; ++y)
            {
                for (std::size_t z = 0; z < parameters_.grid.z; ++z)
                {
                    const std::int64_t frequency_x =
                        detail::signed_grid_frequency(x, parameters_.grid.x);
                    const std::int64_t frequency_y =
                        detail::signed_grid_frequency(y, parameters_.grid.y);
                    const std::int64_t frequency_z =
                        detail::signed_grid_frequency(z, parameters_.grid.z);
                    if (frequency_x == 0 && frequency_y == 0 && frequency_z == 0)
                    {
                        continue;
                    }

                    const auto wavevector = detail::integer_combination(
                        cell_.reciprocal_lattice(), frequency_x, frequency_y, frequency_z);
                    if (detail::vector_norm(wavevector) > parameters_.reciprocal_space_cutoff)
                    {
                        continue;
                    }

                    const std::size_t point      = detail::grid_offset(parameters_.grid, x, y, z);
                    reciprocal_operators_[point] = kernel_.reciprocal_space(wavevector);
                    active_modes_[point]         = true;
                }
            }
        }
    }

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

    /** @brief Return the transform backend adapter. */
    [[nodiscard]] const FftBackend& fft_backend() const noexcept { return fft_backend_; }
    /** @brief Return the batched source-grid forward plan. */
    [[nodiscard]] const fft_plan_type& forward_plan() const noexcept { return forward_plan_; }
    /** @brief Return the batched result-grid backward plan. */
    [[nodiscard]] const fft_plan_type& backward_plan() const noexcept { return backward_plan_; }

   private:
    PeriodicCell                          cell_;
    Kernel                                kernel_;
    ParticleMeshParameters                parameters_;
    std::size_t                           point_count_;
    std::vector<reciprocal_operator_type> reciprocal_operators_;
    std::vector<bool>                     active_modes_;
    FftBackend                            fft_backend_;
    fft_plan_type                         forward_plan_;
    fft_plan_type                         backward_plan_;
};

/**
 * @brief Caller-owned FFT grids for repeated particle-mesh evaluations.
 * @tparam Kernel Kernel used by the associated ``ParticleMeshPlan``.
 * @tparam FftBackend Transform backend used by the plan.
 */
template <detail::ReciprocalSpaceSummationKernel Kernel, HostFftBackend FftBackend>
class ParticleMeshWorkspace
{
   public:
    /** @brief Complex-buffer type supplied by the backend. */
    using buffer_type = typename FftBackend::buffer_type;

    /** @brief Allocate source and result grids compatible with ``plan``. */
    explicit ParticleMeshWorkspace(const ParticleMeshPlan<Kernel, FftBackend>& plan)
        : shape_(plan.parameters().grid),
          source_grid_(plan.fft_backend().make_buffer(plan.forward_plan().required_buffer_size())),
          result_grid_(plan.fft_backend().make_buffer(plan.backward_plan().required_buffer_size()))
    {
    }

    /** @brief Return whether the workspace dimensions match ``plan``. */
    [[nodiscard]] bool supports(const ParticleMeshPlan<Kernel, FftBackend>& plan) const noexcept
    {
        return shape_ == plan.parameters().grid &&
               source_grid_.size() == plan.forward_plan().required_buffer_size() &&
               result_grid_.size() == plan.backward_plan().required_buffer_size();
    }

    /** @brief Borrow the batched source grid. */
    [[nodiscard]] buffer_type& source_grid() noexcept { return source_grid_; }
    /** @brief Borrow the batched result grid. */
    [[nodiscard]] buffer_type& result_grid() noexcept { return result_grid_; }

   private:
    GridShape   shape_;
    buffer_type source_grid_;
    buffer_type result_grid_;
};

/**
 * @brief Evaluate an FFT particle-mesh reciprocal sum into existing storage.
 *
 * Sources are scattered onto the fractional cell grid with trilinear weights.
 * The existing analytical reciprocal operator is applied independently at
 * every active Fourier mode, and the inverse-transformed result is gathered
 * with the same weights. Grid-aligned particles therefore reproduce the
 * corresponding finite direct reciprocal sum up to FFT roundoff. Arbitrary
 * positions currently carry the interpolation error of linear assignment;
 * higher-order assignment is a separate policy to be added next.
 *
 * The function performs no allocation. The zero mode, self correction, and
 * real-space contribution are deliberately outside this reciprocal evaluator.
 */
// clang-format currently produces an unreadable constrained function signature.
// clang-format off
template <detail::ReciprocalSpaceSummationKernel Kernel,
          HostFftBackend                         FftBackend,
          detail::TensorFieldArgument            PositionField,
          detail::TensorFieldArgument            SourceField>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
void particle_mesh_reciprocal_sum_into(
    const ParticleMeshPlan<Kernel, FftBackend>&                    plan,
    const PositionField&                                          positions,
    const SourceField&                                            sources,
    detail::field_view_for_tensor_t<typename Kernel::result_type> results,
    ParticleMeshWorkspace<Kernel, FftBackend>&                    workspace)
// clang-format on
{
    using source_type = typename Kernel::source_type;
    using result_type = typename Kernel::result_type;

    if (positions.size() != sources.size() || positions.size() != results.size())
    {
        throw std::invalid_argument("Position, source, and result counts must match");
    }
    if (!workspace.supports(plan))
    {
        throw std::invalid_argument("Particle-mesh workspace does not match the plan");
    }

    auto& source_grid = workspace.source_grid();
    auto& result_grid = workspace.result_grid();
    source_grid.clear();
    result_grid.clear();
    if (positions.empty())
    {
        return;
    }

    const auto source_offsets = detail::logical_offsets<0, source_type::rank>(sources[0]);
    const auto result_offsets = detail::logical_offsets<0, result_type::rank>(results[0]);
    const auto shape          = plan.parameters().grid;
    const auto point_count    = plan.point_count();

    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        const auto stencil = detail::linear_grid_stencil(plan.cell(), positions[particle], shape);
        const auto source  = sources[particle];
        detail::for_each_stencil_point(
            shape,
            stencil,
            [&](std::size_t point, double weight)
            {
                for (std::size_t component = 0; component < source_type::size; ++component)
                {
                    source_grid.real(component * point_count + point) +=
                        weight * source.data()[source_offsets[component]];
                }
            });
    }

    plan.forward_plan().execute(source_grid);
    const double inverse_volume = 1.0 / plan.cell().volume();
    for (std::size_t point = 0; point < point_count; ++point)
    {
        if (!plan.mode_is_active(point))
        {
            continue;
        }

        source_type structure_real;
        source_type structure_imaginary;
        for (std::size_t component = 0; component < source_type::size; ++component)
        {
            const std::size_t grid_index          = component * point_count + point;
            structure_real.data()[component]      = source_grid.real(grid_index);
            structure_imaginary.data()[component] = source_grid.imaginary(grid_index);
        }

        const auto mode = detail::apply_reciprocal_operator(
            plan.reciprocal_operator(point), structure_real, structure_imaginary);
        for (std::size_t component = 0; component < result_type::size; ++component)
        {
            const std::size_t grid_index      = component * point_count + point;
            result_grid.real(grid_index)      = inverse_volume * mode.real.data()[component];
            result_grid.imaginary(grid_index) = inverse_volume * mode.imaginary.data()[component];
        }
    }
    plan.backward_plan().execute(result_grid);

    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        auto       result  = results[particle];
        const auto stencil = detail::linear_grid_stencil(plan.cell(), positions[particle], shape);
        for (std::size_t component = 0; component < result_type::size; ++component)
        {
            result.data()[result_offsets[component]] = 0.0;
        }
        detail::for_each_stencil_point(
            shape,
            stencil,
            [&](std::size_t point, double weight)
            {
                for (std::size_t component = 0; component < result_type::size; ++component)
                {
                    result.data()[result_offsets[component]] +=
                        weight * result_grid.real(component * point_count + point);
                }
            });
    }
}

/** @brief Allocating convenience wrapper for ``particle_mesh_reciprocal_sum_into``. */
// clang-format currently produces an unreadable constrained function signature.
// clang-format off
template <detail::ReciprocalSpaceSummationKernel Kernel,
          HostFftBackend                         FftBackend,
          detail::TensorFieldArgument            PositionField,
          detail::TensorFieldArgument            SourceField>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto particle_mesh_reciprocal_sum(
    const ParticleMeshPlan<Kernel, FftBackend>& plan,
    const PositionField&                       positions,
    const SourceField&                         sources)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
// clang-format on
{
    detail::field_for_tensor_t<typename Kernel::result_type> results(positions.size());
    ParticleMeshWorkspace                                    workspace(plan);
    particle_mesh_reciprocal_sum_into(plan, positions, sources, results.view(), workspace);
    return results;
}

}  // namespace libewald
