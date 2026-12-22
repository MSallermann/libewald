#pragma once

/**
 * @file ewald/mesh/interpolation.hpp
 * @brief Particle-to-mesh assignment and mesh-to-particle interpolation.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <libewald/core/periodic_cell.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/core/tensor_operations.hpp>
#include <libewald/ewald/mesh/grid.hpp>
#include <libewald/execution/algorithms.hpp>
#include <libewald/execution/concepts.hpp>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>

namespace libewald::mesh
{
/** @brief Signed integer frequency associated with a three-dimensional mesh mode. */
struct GridFrequency
{
    std::int64_t x;  ///< Frequency along the first fractional cell axis.
    std::int64_t y;  ///< Frequency along the second fractional cell axis.
    std::int64_t z;  ///< Frequency along the third fractional cell axis.
};

/**
 * @brief Host mesh storage accessed by particle assignment and interpolation.
 * @tparam Buffer User-provided mesh storage type.
 *
 * Only the real component is used by these operations. ``clear`` must reset
 * the entire underlying transform buffer, including any imaginary component.
 */
// clang-format renders this requires-expression poorly.
// clang-format off
template <class Buffer>
concept MeshBuffer =
    std::floating_point<typename Buffer::value_type> &&
    requires(Buffer& buffer, const Buffer& const_buffer, std::size_t index) {
        { const_buffer.size() } -> std::same_as<std::size_t>;
        { buffer.clear() } -> std::same_as<void>;
        { buffer.real(index) } -> std::same_as<typename Buffer::value_type&>;
        { const_buffer.real(index) } -> std::same_as<const typename Buffer::value_type&>;
    };
// clang-format on

template <class Real>
struct StridedMeshRow
{
    Real*                      values;
    std::size_t                stride;
    LIBEWALD_HOST_DEVICE Real& operator()(std::size_t z) const { return values[z * stride]; }
};

template <class Mesh>
struct IndexedMeshRow
{
    Mesh*                               mesh;
    std::size_t                         base;
    LIBEWALD_HOST_DEVICE decltype(auto) operator()(std::size_t z) const
    {
        return mesh->real(base + z);
    }
};

struct MeshPointVisitorProbe
{
    template <std::floating_point Real>
    void operator()(std::size_t, Real) const noexcept
    {
    }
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

LIBEWALD_HOST_DEVICE inline std::size_t grid_offset(const GridShape& shape,
                                                    std::size_t      x,
                                                    std::size_t      y,
                                                    std::size_t      z) noexcept
{
    return (x * shape.y + y) * shape.z + z;
}

LIBEWALD_HOST_DEVICE inline std::int64_t signed_grid_frequency(std::size_t index,
                                                               std::size_t extent) noexcept
{
    const std::size_t positive_limit = (extent - 1) / 2;
    if (index <= positive_limit)
    {
        return static_cast<std::int64_t>(index);
    }
    return static_cast<std::int64_t>(index) - static_cast<std::int64_t>(extent);
}

LIBEWALD_HOST_DEVICE inline GridFrequency grid_frequency(const GridShape& shape,
                                                         std::size_t      x,
                                                         std::size_t      y,
                                                         std::size_t      z) noexcept
{
    return {
        .x = signed_grid_frequency(x, shape.x),
        .y = signed_grid_frequency(y, shape.y),
        .z = signed_grid_frequency(z, shape.z),
    };
}

template <class Field>
[[nodiscard]] std::size_t required_mesh_size(std::size_t point_count)
{
    using field_type = std::remove_cvref_t<Field>;
    if (point_count > std::numeric_limits<std::size_t>::max() / field_type::tensor_size)
    {
        throw std::length_error("Mesh component count exceeds size_t");
    }
    return point_count * field_type::tensor_size;
}

/**
 * @brief Particle-mesh interpolation policy with a reciprocal assignment window.
 * @tparam Interpolation User-provided interpolation policy type.
 *
 * A policy visits every mesh point coupled to one particle and supplies the
 * corresponding real-space weight. ``fourier_window`` returns the amplitude
 * of one assignment or interpolation operation for a mesh frequency. Using
 * the same policy for scatter and gather therefore produces the squared
 * window.
 */
// clang-format renders this requires-expression poorly.
// clang-format off
template <class Interpolation>
concept MeshInterpolation =
    std::movable<Interpolation> &&
    std::floating_point<typename Interpolation::scalar_type> &&
    requires(const Interpolation& interpolation,
             const PeriodicCell<typename Interpolation::scalar_type>& cell,
             GridShape shape,
             const Tensor<typename Interpolation::scalar_type, 3>& position,
             libewald::mesh::MeshPointVisitorProbe visitor,
             GridFrequency frequency) {
        { interpolation.for_each_point(cell, shape, position, visitor) } -> std::same_as<void>;
        { interpolation.fourier_window(frequency, shape) } -> std::same_as<typename Interpolation::scalar_type>;
    };
/** @brief Optional host batching capability for mesh-to-particle interpolation.
 * Batch methods accept full views plus a particle subrange and support both
 * overwrite and additive writes. The preferred batch size must be positive.
 * Concurrent calls on disjoint output ranges must be safe.
 */
template <class Interpolation, class Positions, class Mesh, class Results>
concept BatchedMeshInterpolation = MeshInterpolation<Interpolation> &&
    requires(const Interpolation& interpolation,
             const PeriodicCell<typename Interpolation::scalar_type>& cell,
             GridShape shape, const Positions& positions, const Mesh& mesh,
             Results& results, std::size_t first, std::size_t count) {
        { interpolation.preferred_gather_batch_size() } noexcept -> std::same_as<std::size_t>;
        { interpolation.template gather_batch<false>(cell, shape, positions, mesh, results, first, count) } -> std::same_as<void>;
        { interpolation.template gather_batch<true>(cell, shape, positions, mesh, results, first, count) } -> std::same_as<void>;
    };
// clang-format on

/**
 * @brief Separable linear interpolation over the eight neighboring mesh points.
 *
 * This is the three-dimensional cloud-in-cell assignment. Its continuous
 * Fourier window is
 *
 * @f[
 * W(\mathbf n) = \prod_{a=1}^3
 * \operatorname{sinc}^2\!\left(\frac{\pi n_a}{N_a}\right).
 * @f]
 *
 * The window is an approximation to the transfer function of the sampled
 * particle assignment; position-dependent aliases remain on a finite mesh.
 */
template <std::floating_point Real = double>
class TrilinearMeshInterpolation
{
   public:
    /// @brief Precision of mesh weights and coordinates.
    using scalar_type = Real;
    /**
     * @brief Visit the eight periodic mesh points coupled to ``position``.
     * @tparam Position Rank-one three-component Cartesian position tensor.
     * @tparam Callback Callable accepting a flattened point index and weight.
     * @param cell Periodic cell used to obtain fractional coordinates.
     * @param shape Number of points along each fractional cell axis.
     * @param position Cartesian particle position.
     * @param callback Invoked once for every neighboring mesh point.
     */
    template <libewald::detail::TensorArgument Position, class Callback>
    LIBEWALD_HOST_DEVICE void for_each_point(const PeriodicCell<Real>& cell,
                                             const GridShape&          shape,
                                             const Position&           position,
                                             Callback&&                callback) const
    {
        static_assert(Position::rank == 1 && Position::size == 3);
        // Grid dimensions are validated during preparation, before device dispatch.

        Tensor<Real, 3> fractional;
        for (std::size_t row = 0; row < 3; ++row)
        {
            const TensorView<const Real, 3> inverse_row(cell.inverse_lattice().data() + 3 * row);
            if constexpr (std::same_as<typename Position::value_type, Real>)
                fractional(row) = tensor_dot(inverse_row, position);
            else
                // Preserve per-term conversion for mixed-precision positions.
                for (std::size_t column = 0; column < 3; ++column)
                    fractional(row) += inverse_row(column) * position(column);
        }

        std::size_t       indices[3][2]{};
        Real              weights[3][2]{};
        const std::size_t extents[3]{shape.x, shape.y, shape.z};
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            fractional(axis) -= std::floor(fractional(axis));
            const Real scaled = fractional(axis) * static_cast<Real>(extents[axis]);
            const Real base   = std::floor(scaled);
            auto       index  = static_cast<std::size_t>(base);
            Real       offset = scaled - base;

            // Rounding can place a value immediately below one on the upper
            // boundary. Map that boundary back to the periodic origin.
            if (index == extents[axis])
            {
                index  = 0;
                offset = Real{0};
            }
            indices[axis][0] = index;
            indices[axis][1] = (index + 1) % extents[axis];
            weights[axis][0] = Real{1} - offset;
            weights[axis][1] = offset;
        }

        for (std::size_t x = 0; x < 2; ++x)
        {
            for (std::size_t y = 0; y < 2; ++y)
            {
                for (std::size_t z = 0; z < 2; ++z)
                {
                    const Real        weight = weights[0][x] * weights[1][y] * weights[2][z];
                    const std::size_t point  = libewald::mesh::grid_offset(
                        shape, indices[0][x], indices[1][y], indices[2][z]);
                    callback(point, weight);
                }
            }
        }
    }

    /**
     * @brief Return the continuous cloud-in-cell window for one mesh mode.
     * @param frequency Signed integer mesh frequency.
     * @param shape Mesh dimensions used to normalize the frequency.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE Real fourier_window(GridFrequency    frequency,
                                                           const GridShape& shape) const noexcept
    {
        return axis_window(frequency.x, shape.x) * axis_window(frequency.y, shape.y) *
               axis_window(frequency.z, shape.z);
    }

   private:
    [[nodiscard]] LIBEWALD_HOST_DEVICE static Real axis_window(std::int64_t frequency,
                                                               std::size_t  extent) noexcept
    {
        if (frequency == 0)
        {
            return Real{1};
        }
        const Real argument =
            std::numbers::pi_v<Real> * static_cast<Real>(frequency) / static_cast<Real>(extent);
        const Real sinc = std::sin(argument) / argument;
        return sinc * sinc;
    }
};

static_assert(MeshInterpolation<TrilinearMeshInterpolation<>>);

/**
 * @brief Cardinal B-spline interpolation with a compile-time assignment order.
 * @tparam Order Number of mesh points used along each axis. The polynomial
 * degree is ``Order - 1``. The default order of four is a cubic B-spline.
 *
 * A particle is coupled to ``Order`` consecutive periodic mesh points along
 * each fractional cell axis and therefore to ``Order^3`` points in three
 * dimensions. The weights are generated by the cardinal B-spline recurrence,
 * form a partition of unity, and require no dynamic allocation.
 *
 * The continuous Fourier window is
 *
 * @f[
 * W(\mathbf n) = \prod_{a=1}^3
 * \operatorname{sinc}^{P}\!\left(\frac{\pi n_a}{N_a}\right),
 * \qquad P = \text{Order}.
 * @f]
 *
 * Order two is identical to ``TrilinearMeshInterpolation``. Higher orders
 * attenuate aliases more strongly at the cost of visiting more mesh points.
 */
template <std::size_t Order = 4, std::floating_point Real = double>
class BSplineMeshInterpolation
{
    static_assert(Order > 0, "B-spline interpolation order must be positive");

   public:
    /// @brief Precision of mesh weights and coordinates.
    using scalar_type = Real;
    /** @brief Number of mesh points coupled along each fractional cell axis. */
    static constexpr std::size_t order = Order;

    /// @brief Exact policy type opting into tensor-product gathers.
    using separable_interpolation = BSplineMeshInterpolation;

    /// @brief Separable periodic indices and weights for one particle.
    struct Stencil
    {
        std::array<std::array<std::size_t, Order>, 3> indices{};
        std::array<std::array<Real, Order>, 3>        weights{};
    };

    /** @brief Prepare separable axis indices and weights once for a particle.
     * The compact stencil can be reused across component blocks; it contains
     * no particle values and is invalidated by changes to position, cell or grid.
     */
    template <libewald::detail::TensorArgument Position>
    [[nodiscard]] LIBEWALD_HOST_DEVICE Stencil stencil(const PeriodicCell<Real>& cell,
                                                       const GridShape&          shape,
                                                       const Position&           position) const
    {
        static_assert(Position::rank == 1 && Position::size == 3);
        // Grid dimensions are validated during preparation, before device dispatch.

        Tensor<Real, 3> fractional;
        for (std::size_t row = 0; row < 3; ++row)
        {
            const TensorView<const Real, 3> inverse_row(cell.inverse_lattice().data() + 3 * row);
            if constexpr (std::same_as<typename Position::value_type, Real>)
                fractional(row) = tensor_dot(inverse_row, position);
            else
                // Preserve per-term conversion for mixed-precision positions.
                for (std::size_t column = 0; column < 3; ++column)
                    fractional(row) += inverse_row(column) * position(column);
        }

        Stencil           result;
        auto&             indices = result.indices;
        auto&             weights = result.weights;
        const std::size_t extents[3]{shape.x, shape.y, shape.z};
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            fractional(axis) -= std::floor(fractional(axis));
            Real scaled = fractional(axis) * static_cast<Real>(extents[axis]);

            // Odd-order centered B-splines are shifted by half a grid spacing.
            // This makes order one nearest-grid-point assignment and keeps all
            // orders centered on the physical mesh points.
            if constexpr (Order % 2 == 1)
            {
                scaled += Real{0.5};
            }

            const Real base_value = std::floor(scaled);
            auto       base       = static_cast<std::size_t>(base_value);
            if (base >= extents[axis])
            {
                base -= extents[axis];
            }
            const Real offset = scaled - base_value;
            weights[axis]     = assignment_weights(offset);

            const std::size_t left_offset = ((Order - 1) / 2) % extents[axis];
            std::size_t       index =
                base >= left_offset ? base - left_offset : extents[axis] - (left_offset - base);
            for (std::size_t point = 0; point < Order; ++point)
            {
                indices[axis][point] = index;
                ++index;
                if (index == extents[axis])
                {
                    index = 0;
                }
            }
        }

        return result;
    }

    /**
     * @brief Visit the ``Order^3`` periodic mesh points coupled to ``position``.
     * @tparam Position Rank-one three-component Cartesian position tensor.
     * @tparam Callback Callable accepting a flattened point index and weight.
     * @param cell Periodic cell used to obtain fractional coordinates.
     * @param shape Number of points along each fractional cell axis.
     * @param position Cartesian particle position.
     * @param callback Invoked once for every point in the assignment stencil.
     *
     * Repeated point indices are possible when an axis contains fewer than
     * ``Order`` mesh points. Their individual contributions add to the
     * correct periodic assignment weight.
     */
    template <libewald::detail::TensorArgument Position, class Callback>
    LIBEWALD_HOST_DEVICE void for_each_point(const PeriodicCell<Real>& cell,
                                             const GridShape&          shape,
                                             const Position&           position,
                                             Callback&&                callback) const
    {
        const auto  prepared = stencil(cell, shape, position);
        const auto& indices  = prepared.indices;
        const auto& weights  = prepared.weights;
        for (std::size_t x = 0; x < Order; ++x)
        {
            for (std::size_t y = 0; y < Order; ++y)
            {
                for (std::size_t z = 0; z < Order; ++z)
                {
                    const Real        weight = weights[0][x] * weights[1][y] * weights[2][z];
                    const std::size_t point  = libewald::mesh::grid_offset(
                        shape, indices[0][x], indices[1][y], indices[2][z]);
                    callback(point, weight);
                }
            }
        }
    }

    /**
     * @brief Return the continuous cardinal B-spline window for one mesh mode.
     * @param frequency Signed integer mesh frequency.
     * @param shape Mesh dimensions used to normalize the frequency.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE Real fourier_window(GridFrequency    frequency,
                                                           const GridShape& shape) const noexcept
    {
        return axis_window(frequency.x, shape.x) * axis_window(frequency.y, shape.y) *
               axis_window(frequency.z, shape.z);
    }

   private:
    [[nodiscard]] LIBEWALD_HOST_DEVICE static std::array<Real, Order> assignment_weights(
        Real offset) noexcept
    {
        std::array<Real, Order> result{};
        if constexpr (Order == 1)
        {
            result[0] = Real{1};
            return result;
        }

        result[0] = Real{1} - offset;
        result[1] = offset;
        for (std::size_t current_order = 3; current_order <= Order; ++current_order)
        {
            const Real denominator    = static_cast<Real>(current_order - 1);
            result[current_order - 1] = offset * result[current_order - 2] / denominator;
            for (std::size_t reverse = 1; reverse <= current_order - 2; ++reverse)
            {
                const std::size_t index = current_order - reverse - 1;
                result[index] =
                    ((offset + static_cast<Real>(reverse)) * result[index - 1] +
                     (static_cast<Real>(current_order - reverse) - offset) * result[index]) /
                    denominator;
            }
            result[0] = (Real{1} - offset) * result[0] / denominator;
        }
        return result;
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE static Real axis_window(std::int64_t frequency,
                                                               std::size_t  extent) noexcept
    {
        if (frequency == 0)
        {
            return Real{1};
        }
        const Real argument =
            std::numbers::pi_v<Real> * static_cast<Real>(frequency) / static_cast<Real>(extent);
        const Real sinc = std::sin(argument) / argument;
        Real       window{Real{1}};
        for (std::size_t exponent = 0; exponent < Order; ++exponent)
        {
            window *= sinc;
        }
        return window;
    }
};

/** @brief Cubic cardinal B-spline interpolation over four points per axis. */
template <std::floating_point Real = double>
using CubicBSplineMeshInterpolation = BSplineMeshInterpolation<4, Real>;

static_assert(MeshInterpolation<BSplineMeshInterpolation<1>>);
static_assert(MeshInterpolation<BSplineMeshInterpolation<2>>);
static_assert(MeshInterpolation<CubicBSplineMeshInterpolation<>>);

// Resolve padded/interleaved storage once per z row. Custom mesh buffers only
// need real(index); they retain their original logical-index access semantics.
template <bool Strided = true, class Mesh>
LIBEWALD_HOST_DEVICE auto mesh_row(Mesh& mesh, std::size_t row_index, std::size_t row_extent)
{
    const auto base = row_index * row_extent;
    if constexpr (Strided && requires {
                      mesh.row_data(row_index);
                      mesh.value_stride();
                  })
        return StridedMeshRow{mesh.row_data(row_index), mesh.value_stride()};
    else if constexpr (Strided && requires { mesh.value_stride(); })
    {
        auto* values = &mesh.real(base);
        return StridedMeshRow{values, mesh.value_stride()};
    }
    else
        return IndexedMeshRow{&mesh, base};
}

// The executor selects ordinary or atomic addition. CPU and CUDA evaluate
// exactly the same assignment stencil. A component range permits host tasks
// to own disjoint grids without duplicating interpolation arithmetic.
template <class Interpolation, class Position, class Source, class Mesh, class Add>
LIBEWALD_HOST_DEVICE void scatter_particle(
    const Interpolation&                                     interpolation,
    const PeriodicCell<typename Interpolation::scalar_type>& cell,
    GridShape                                                shape,
    std::size_t                                              points,
    const Position&                                          position,
    const Source&                                            source,
    Mesh&                                                    mesh,
    Add                                                      add,
    std::size_t                                              first_component = 0,
    std::size_t                                              component_count = Source::size)
{
#if defined(__CUDA_ARCH__) || (defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__)
    // Hoisting rows benefits scalar GPU assignment. Multi-component trials
    // regress at larger particle counts, so retain their existing strategy.
    constexpr bool row_scatter = Source::size == 1;
#else
    constexpr bool row_scatter = true;
#endif
    // Runtime B-spline policies use the same row-wise implementation as their
    // fixed-order counterparts; custom interpolation policies stay untouched.
    if constexpr (row_scatter && requires {
                      requires std::same_as<Interpolation,
                                            typename Interpolation::dispatched_interpolation>;
                  })
    {
        interpolation.visit(
            [&](const auto& fixed)
            {
                scatter_particle(fixed,
                                 cell,
                                 shape,
                                 points,
                                 position,
                                 source,
                                 mesh,
                                 add,
                                 first_component,
                                 component_count);
            });
        return;
    }
    const auto offsets = libewald::detail::logical_offsets<0, Source::rank>(source);
    using Real         = typename Interpolation::scalar_type;

    // Separable policies expose their stencil so assignment can follow the
    // component-major mesh layout. Each source component is loaded once, and
    // the product of the x/y weights is reused for the contiguous z row.
    if constexpr (requires {
                      typename Interpolation::separable_interpolation;
                      Interpolation::separable_interpolation::order;
                      interpolation.stencil(cell, shape, position);
                  })
    {
        using Separable               = typename Interpolation::separable_interpolation;
        constexpr std::size_t Order   = Separable::order;
        const auto            stencil = interpolation.stencil(cell, shape, position);
        for (std::size_t c = first_component; c < first_component + component_count; ++c)
        {
            const Real source_value = source.data()[offsets[c]];
            for (std::size_t x = 0; x < Order; ++x)
                for (std::size_t y = 0; y < Order; ++y)
                {
                    const Real xy_weight = stencil.weights[0][x] * stencil.weights[1][y];
                    const auto base =
                        (c * shape.x + stencil.indices[0][x]) * shape.y + stencil.indices[1][y];
                    const auto row = mesh_row<row_scatter>(mesh, base, shape.z);
                    for (std::size_t z = 0; z < Order; ++z)
                    {
                        add(row(stencil.indices[2][z]),
                            xy_weight * stencil.weights[2][z] * source_value);
                    }
                }
        }
    }
    else
    {
        std::array<Real, Source::size> source_values{};
        for (std::size_t c = first_component; c < first_component + component_count; ++c)
            source_values[c] = source.data()[offsets[c]];
        interpolation.for_each_point(
            cell,
            shape,
            position,
            [&](std::size_t point, Real weight)
            {
                for (std::size_t c = first_component; c < first_component + component_count; ++c)
                    add(mesh.real(c * points + point), weight * source_values[c]);
            });
    }
}

template <bool Add = false, class Interpolation, class Position, class Mesh, class Result>
LIBEWALD_HOST_DEVICE void gather_particle(
    const Interpolation&                                     interpolation,
    const PeriodicCell<typename Interpolation::scalar_type>& cell,
    GridShape                                                shape,
    std::size_t                                              points,
    const Position&                                          position,
    const Mesh&                                              mesh,
    Result                                                   result)
{
    using Real = typename Interpolation::scalar_type;
    Tensor<Real, Result::size> value;
#if defined(__CUDA_ARCH__) || (defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__)
    constexpr bool row_gather = Result::size <= 4;
#else
    constexpr bool row_gather = true;
#endif
    // Dispatch only the gather, preserving fixed-size separable loops without
    // instantiating an entire PME plan for each runtime spline order.
    if constexpr (row_gather && requires {
                      requires std::same_as<Interpolation,
                                            typename Interpolation::dispatched_interpolation>;
                  })
    {
        interpolation.visit(
            [&](const auto& fixed)
            { gather_particle<Add>(fixed, cell, shape, points, position, mesh, result); });
        return;
    }
    // Tensor-product interpolation factors the weight multiplications and
    // visits each component grid along its contiguous z axis. Large GPU
    // outputs retain the point-major fallback to limit per-thread state.
    if constexpr (row_gather && requires {
                      requires std::same_as<Interpolation,
                                            typename Interpolation::separable_interpolation>;
                  })
    {
        const auto stencil = interpolation.stencil(cell, shape, position);
        for (std::size_t c = 0; c < Result::size; ++c)
            for (std::size_t x = 0; x < stencil.indices[0].size(); ++x)
            {
                Real y_sum{};
                for (std::size_t y = 0; y < stencil.indices[1].size(); ++y)
                {
                    const auto base =
                        (c * shape.x + stencil.indices[0][x]) * shape.y + stencil.indices[1][y];
                    const auto row = mesh_row(mesh, base, shape.z);
                    Real       z_sum{};
                    for (std::size_t z = 0; z < stencil.indices[2].size(); ++z)
                        z_sum += stencil.weights[2][z] * row(stencil.indices[2][z]);
                    y_sum += stencil.weights[1][y] * z_sum;
                }
                value(c) += stencil.weights[0][x] * y_sum;
            }
    }
    else
        interpolation.for_each_point(cell,
                                     shape,
                                     position,
                                     [&](std::size_t point, Real weight)
                                     {
                                         for (std::size_t c = 0; c < Result::size; ++c)
                                             value(c) += weight * mesh.real(c * points + point);
                                     });
    const auto offsets = libewald::detail::logical_offsets<0, Result::rank>(result);
    for (std::size_t c = 0; c < Result::size; ++c)
    {
        if constexpr (Add)
            result.data()[offsets[c]] += value(c);
        else
            result.data()[offsets[c]] = value(c);
    }
}
// Shared host dispatch for public gathers and prepared PME evaluations. Policies
// own the batching strategy; interaction kernels do not participate.
template <bool Add = false,
          class Interpolation,
          class Positions,
          class Mesh,
          class Results,
          HostExecutionPolicy Executor>
void submit_mesh_gather(const Interpolation&                                     interpolation,
                        const PeriodicCell<typename Interpolation::scalar_type>& cell,
                        GridShape                                                shape,
                        const Positions&                                         positions,
                        const Mesh&                                              mesh,
                        Results&                                                 results,
                        const Executor&                                          executor)
{
    if constexpr (BatchedMeshInterpolation<Interpolation, Positions, Mesh, Results>)
    {
        const auto batch = interpolation.preferred_gather_batch_size();
        if (batch == 0) throw std::invalid_argument("Mesh gather batch size must be positive");
        executor.for_each(positions.size() / batch + (positions.size() % batch != 0),
                          [&](std::size_t block)
                          {
                              const auto first = block * batch;
                              interpolation.template gather_batch<Add>(
                                  cell,
                                  shape,
                                  positions,
                                  mesh,
                                  results,
                                  first,
                                  std::min(batch, positions.size() - first));
                          });
    }
    else
        executor.for_each(positions.size(),
                          [&](std::size_t particle)
                          {
                              gather_particle<Add>(interpolation,
                                                   cell,
                                                   shape,
                                                   shape.point_count(),
                                                   positions[particle],
                                                   mesh,
                                                   results[particle]);
                          });
}

/**
 * @brief Assign a half-open particle range to an existing mesh.
 * @param interpolation Particle assignment policy.
 * @param cell Periodic simulation cell.
 * @param shape Number of mesh points along each fractional cell axis.
 * @param positions Cartesian particle positions.
 * @param sources Tensor-valued particle sources.
 * @param first_particle Inclusive first particle index.
 * @param last_particle Exclusive last particle index.
 * @param mesh Mesh accumulated into by this range.
 *
 * The caller supplies an independent mesh for each concurrent range so
 * particle updates never race. The range must be nonempty and the fields and
 * mesh must already have been validated by the caller.
 */
// clang-format off
template <MeshInterpolation Interpolation,
          libewald::detail::TensorFieldArgument PositionField,
          libewald::detail::TensorFieldArgument SourceField,
          MeshBuffer Buffer>
    requires(libewald::detail::field_matches_tensor<PositionField, Tensor<typename Interpolation::scalar_type, 3>>() &&
             std::same_as<typename std::remove_cvref_t<SourceField>::value_type, typename Interpolation::scalar_type> &&
             std::same_as<typename Buffer::value_type, typename Interpolation::scalar_type>)
void scatter_to_mesh_range(const Interpolation& interpolation,
                           const PeriodicCell<typename Interpolation::scalar_type>& cell,
                           const GridShape& shape,
                           const PositionField& positions,
                           const SourceField& sources,
                           std::size_t first_particle,
                           std::size_t last_particle,
                           Buffer& mesh)
// clang-format on
{
    const auto points = shape.point_count();
    for (std::size_t particle = first_particle; particle < last_particle; ++particle)
        libewald::mesh::scatter_particle(interpolation,
                                         cell,
                                         shape,
                                         points,
                                         positions[particle],
                                         sources[particle],
                                         mesh,
                                         libewald::execution::AddMeshValue{});
}

/**
 * @brief Assign tensor-valued particle sources to a component-major mesh.
 * @tparam Interpolation Particle assignment policy.
 * @tparam PositionField Owning field or field view of Cartesian positions.
 * @tparam SourceField Owning field or field view of tensor sources.
 * @tparam Buffer Mutable component-major mesh storage.
 * @param interpolation Particle assignment policy.
 * @param cell Periodic simulation cell.
 * @param shape Number of mesh points along each fractional cell axis.
 * @param positions Cartesian particle positions.
 * @param sources Tensor sources carried by the particles.
 * @param mesh Destination mesh, cleared before assignment.
 * @throws std::invalid_argument If field counts or mesh size do not match.
 * @throws std::length_error If the required mesh size exceeds ``size_t``.
 *
 * The mesh is cleared before assignment. The operation performs no allocation.
 * Each tensor component occupies one consecutive grid of ``shape.point_count()``
 * values.
 */
// clang-format renders this constrained function signature poorly.
// clang-format off
template <MeshInterpolation Interpolation,
          libewald::detail::TensorFieldArgument PositionField,
          libewald::detail::TensorFieldArgument SourceField,
          MeshBuffer Buffer>
    requires(libewald::detail::field_matches_tensor<PositionField, Tensor<typename Interpolation::scalar_type, 3>>() &&
             std::same_as<typename std::remove_cvref_t<SourceField>::value_type, typename Interpolation::scalar_type> &&
             std::same_as<typename Buffer::value_type, typename Interpolation::scalar_type>)
void scatter_to_mesh(const Interpolation& interpolation,
                     const PeriodicCell<typename Interpolation::scalar_type>& cell,
                     const GridShape& shape,
                     const PositionField& positions,
                     const SourceField& sources,
                     Buffer& mesh)
// clang-format on
{
    if (positions.size() != sources.size())
    {
        throw std::invalid_argument("Position and source counts must match");
    }

    const std::size_t point_count = shape.point_count();
    if (mesh.size() != libewald::mesh::required_mesh_size<SourceField>(point_count))
    {
        throw std::invalid_argument("Source mesh size does not match the field and grid");
    }
    mesh.clear();
    if (positions.empty())
    {
        return;
    }
    scatter_to_mesh_range(
        interpolation, cell, shape, positions, sources, 0, positions.size(), mesh);
}

/**
 * @brief Interpolate a component-major real mesh back to particle results.
 * @tparam Interpolation Particle interpolation policy.
 * @tparam PositionField Owning field or field view of Cartesian positions.
 * @tparam Buffer Readable component-major mesh storage.
 * @tparam ResultField Mutable owning field or field view for tensor results.
 * @param interpolation Particle interpolation policy.
 * @param cell Periodic simulation cell.
 * @param shape Number of mesh points along each fractional cell axis.
 * @param positions Cartesian particle positions.
 * @param mesh Source mesh.
 * @param results Particle results overwritten by interpolation.
 * @param executor Loop executor used for independent particle gathers.
 * @throws std::invalid_argument If field counts or mesh size do not match.
 * @throws std::length_error If the required mesh size exceeds ``size_t``.
 *
 * Existing result values are overwritten. The operation performs no
 * allocation and uses the same particle weights as ``scatter_to_mesh``.
 */
// clang-format renders this constrained function signature poorly.
// clang-format off
template <MeshInterpolation Interpolation,
          libewald::detail::TensorFieldArgument PositionField,
          MeshBuffer Buffer,
          libewald::detail::TensorFieldArgument ResultField,
          HostExecutionPolicy Executor>
    requires(libewald::detail::field_matches_tensor<PositionField, Tensor<typename Interpolation::scalar_type, 3>>() &&
             std::same_as<typename std::remove_cvref_t<ResultField>::value_type, typename Interpolation::scalar_type> &&
             std::same_as<typename Buffer::value_type, typename Interpolation::scalar_type>)
void gather_from_mesh(const Interpolation& interpolation,
                      const PeriodicCell<typename Interpolation::scalar_type>& cell,
                      const GridShape& shape,
                      const PositionField& positions,
                      const Buffer& mesh,
                      ResultField&& results,
                      const Executor& executor)
// clang-format on
{
    if (positions.size() != results.size())
    {
        throw std::invalid_argument("Position and result counts must match");
    }

    const std::size_t point_count = shape.point_count();
    if (mesh.size() != libewald::mesh::required_mesh_size<ResultField>(point_count))
    {
        throw std::invalid_argument("Result mesh size does not match the field and grid");
    }
    if (positions.empty())
    {
        return;
    }

    libewald::mesh::submit_mesh_gather(
        interpolation, cell, shape, positions, mesh, results, executor);
}

}  // namespace libewald::mesh
// Preserve the established application-facing names.
namespace libewald
{
using mesh::BatchedMeshInterpolation;
using mesh::BSplineMeshInterpolation;
using mesh::CubicBSplineMeshInterpolation;
using mesh::gather_from_mesh;
using mesh::GridFrequency;
using mesh::MeshBuffer;
using mesh::MeshInterpolation;
using mesh::scatter_to_mesh;
using mesh::scatter_to_mesh_range;
using mesh::TrilinearMeshInterpolation;
}  // namespace libewald
