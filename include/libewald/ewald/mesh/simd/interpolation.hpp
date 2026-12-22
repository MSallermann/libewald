#pragma once

/** @file ewald/mesh/simd/interpolation.hpp
 * @brief Optional Highway mesh-to-particle interpolation.
 */
#include <libewald/ewald/mesh/differential.hpp>
#include <libewald/ewald/mesh/dynamic_interpolation.hpp>
#include <libewald/ewald/mesh/fft.hpp>
#include <libewald/ewald/mesh/interpolation.hpp>
#include <libewald/kernels/simd/batch.hpp>

namespace libewald::mesh
{
/// @brief Independent dimensions along which mesh interpolation can use SIMD.
enum class MeshSimdAxis
{
    stencil,
    particles
};

/** @brief B-spline assignment with optional host SIMD interpolation.
 * SIMD lanes contain scalar mesh samples, never tensor-valued SIMD elements.
 * Spectral assignment and the Fourier window are inherited from the ordinary policy.
 * Both algorithms reuse a particle's stencil across all result components.
 */
template <std::size_t         Order = 4,
          std::floating_point Real  = double,
          MeshSimdAxis        Axis  = MeshSimdAxis::stencil>
class SimdBSplineMeshInterpolation : public BSplineMeshInterpolation<Order, Real>
{
    using Base = BSplineMeshInterpolation<Order, Real>;
    using Tag  = libewald::kernels::simd::hn::CappedTag<
        Real,
        Axis == MeshSimdAxis::stencil ? std::min(Order, 64 / sizeof(Real)) : 64 / sizeof(Real)>;
    static constexpr auto capacity = libewald::kernels::simd::hn::MaxLanes(Tag{});

    template <class D, class Mesh>
    HWY_INLINE static auto load_row(
        D d, const Mesh& mesh, std::size_t row_index, std::size_t row_extent, std::size_t z)
    {
        namespace hn     = libewald::kernels::simd::hn;
        const auto first = row_index * row_extent + z;
        if constexpr (std::same_as<std::remove_cvref_t<Mesh>, ComplexView<Real>> ||
                      std::same_as<std::remove_cvref_t<Mesh>, ComplexView<const Real>>)
        {
            hn::Vec<D> real, imaginary;
            hn::LoadInterleaved2(d, mesh.data() + 2 * first, real, imaginary);
            return real;
        }
        else if constexpr (std::same_as<std::remove_cvref_t<Mesh>, SpatialView<Real>> ||
                           std::same_as<std::remove_cvref_t<Mesh>, SpatialView<const Real>>)
        {
            const auto* row = mesh.row_data(row_index) + z * mesh.value_stride();
            if (mesh.value_stride() == 1) return hn::LoadU(d, row);
            hn::Vec<D> real, imaginary;
            hn::LoadInterleaved2(d, row, real, imaginary);
            return real;
        }
        else
        {
            std::array<Real, hn::MaxLanes(D{})> values;
            for (std::size_t l = 0; l < hn::Lanes(d); ++l) values[l] = mesh.real(first + l);
            return hn::LoadU(d, values.data());
        }
    }

    template <bool Add, class Result>
    HWY_INLINE static void write(Result result, std::size_t component, Real value)
    {
        const auto offsets = libewald::detail::logical_offsets<0, Result::rank>(result);
        if constexpr (Add)
            result.data()[offsets[component]] += value;
        else
            result.data()[offsets[component]] = value;
    }

    template <bool Add, class Positions, class Mesh, class Results>
    void stencil_batch(const PeriodicCell<Real>& cell,
                       GridShape                 shape,
                       const Positions&          positions,
                       const Mesh&               mesh,
                       Results&                  results,
                       std::size_t               first,
                       std::size_t               count) const
    {
        namespace hn = libewald::kernels::simd::hn;
        const Tag  d;
        const auto lanes = hn::Lanes(d);
        for (auto particle = first; particle < first + count; ++particle)
        {
            const auto stencil = this->stencil(cell, shape, positions[particle]);
            for (std::size_t c = 0; c < Results::tensor_size; ++c)
            {
                Real        value{};
                std::size_t z = 0;
                // Keep z lanes independent through both outer contractions;
                // one horizontal reduction finishes a whole stencil block.
                for (; z + lanes <= Order; z += lanes)
                {
                    auto x_sum = hn::Zero(d);
                    for (std::size_t x = 0; x < Order; ++x)
                    {
                        auto y_sum = hn::Zero(d);
                        for (std::size_t y = 0; y < Order; ++y)
                        {
                            const auto row_index = (c * shape.x + stencil.indices[0][x]) * shape.y +
                                                   stencil.indices[1][y];
                            const auto base      = row_index * shape.z;
                            auto       values    = hn::Zero(d);
                            if (stencil.indices[2][z] + lanes <= shape.z)
                                values =
                                    load_row(d, mesh, row_index, shape.z, stencil.indices[2][z]);
                            else
                            {
                                std::array<Real, capacity> gathered;
                                for (std::size_t l = 0; l < lanes; ++l)
                                    gathered[l] = mesh.real(base + stencil.indices[2][z + l]);
                                values = hn::LoadU(d, gathered.data());
                            }
                            y_sum =
                                hn::Add(y_sum, hn::Mul(values, hn::Set(d, stencil.weights[1][y])));
                        }
                        x_sum = hn::Add(x_sum, hn::Mul(y_sum, hn::Set(d, stencil.weights[0][x])));
                    }
                    value += hn::ReduceSum(
                        d, hn::Mul(x_sum, hn::LoadU(d, stencil.weights[2].data() + z)));
                }
                for (; z < Order; ++z)
                {
                    Real x_sum{};
                    for (std::size_t x = 0; x < Order; ++x)
                    {
                        Real y_sum{};
                        for (std::size_t y = 0; y < Order; ++y)
                        {
                            const auto row_index = (c * shape.x + stencil.indices[0][x]) * shape.y +
                                                   stencil.indices[1][y];
                            const auto row = libewald::mesh::mesh_row(mesh, row_index, shape.z);
                            y_sum += stencil.weights[1][y] * row(stencil.indices[2][z]);
                        }
                        x_sum += stencil.weights[0][x] * y_sum;
                    }
                    value += stencil.weights[2][z] * x_sum;
                }
                write<Add>(results[particle], c, value);
            }
        }
    }

    template <bool Add, class Positions, class Mesh, class Results>
    void particle_batch(const PeriodicCell<Real>& cell,
                        GridShape                 shape,
                        const Positions&          positions,
                        const Mesh&               mesh,
                        Results&                  results,
                        std::size_t               first,
                        std::size_t               count) const
    {
        namespace hn = libewald::kernels::simd::hn;
        const Tag  d;
        const auto lanes    = hn::Lanes(d);
        const auto points   = shape.point_count();
        auto       particle = first;
        for (; particle + lanes <= first + count; particle += lanes)
        {
            std::array<std::array<std::array<std::size_t, capacity>, Order>, 3> indices;
            std::array<std::array<std::array<Real, capacity>, Order>, 3>        weights;
            for (std::size_t l = 0; l < lanes; ++l)
            {
                const auto s = this->stencil(cell, shape, positions[particle + l]);
                for (std::size_t a = 0; a < 3; ++a)
                    for (std::size_t j = 0; j < Order; ++j)
                    {
                        indices[a][j][l] = s.indices[a][j];
                        weights[a][j][l] = s.weights[a][j];
                    }
            }
            for (std::size_t c = 0; c < Results::tensor_size; ++c)
            {
                auto value = hn::Zero(d);
                for (std::size_t x = 0; x < Order; ++x)
                {
                    auto y_sum = hn::Zero(d);
                    for (std::size_t y = 0; y < Order; ++y)
                    {
                        auto z_sum = hn::Zero(d);
                        for (std::size_t z = 0; z < Order; ++z)
                        {
                            std::array<Real, capacity> gathered;
                            for (std::size_t l = 0; l < lanes; ++l)
                                gathered[l] = mesh.real(
                                    c * points +
                                    (indices[0][x][l] * shape.y + indices[1][y][l]) * shape.z +
                                    indices[2][z][l]);
                            z_sum = hn::Add(z_sum,
                                            hn::Mul(hn::LoadU(d, gathered.data()),
                                                    hn::LoadU(d, weights[2][z].data())));
                        }
                        y_sum = hn::Add(y_sum, hn::Mul(z_sum, hn::LoadU(d, weights[1][y].data())));
                    }
                    value = hn::Add(value, hn::Mul(y_sum, hn::LoadU(d, weights[0][x].data())));
                }
                std::array<Real, capacity> values;
                hn::StoreU(value, d, values.data());
                for (std::size_t l = 0; l < lanes; ++l)
                    write<Add>(results[particle + l], c, values[l]);
            }
        }
        for (; particle < first + count; ++particle)
            libewald::mesh::gather_particle<Add>(static_cast<const Base&>(*this),
                                                 cell,
                                                 shape,
                                                 points,
                                                 positions[particle],
                                                 mesh,
                                                 results[particle]);
    }

   public:
    /** @brief Add differentiated sources to an exclusively owned range of x planes.
     * The caller clears the mesh and schedules nonoverlapping [first_x, last_x)
     * slabs. Each slab scans the source particles, retaining their order, and
     * updates only its own rows. SIMD lanes cover z weights and mesh values;
     * wrapped/tail lanes use scalar additions, including repeated periodic
     * indices on meshes smaller than the stencil. No atomic updates or dynamic
     * scratch allocation are needed. Both axis policies use stencil lanes.
     */
    template <class Map, class Positions, class Sources, class Mesh>
        requires(Order >= Map::max_order + 2)
    void scatter_differential_slab(const PeriodicCell<Real>&      cell,
                                   GridShape                      shape,
                                   const typename Map::term_type* terms,
                                   std::size_t                    term_count,
                                   const Positions&               positions,
                                   const Sources&                 sources,
                                   Mesh                           mesh,
                                   std::size_t                    first_x,
                                   std::size_t                    last_x) const
    {
        static_assert(Sources::tensor_size == Map::input_components);
        namespace hn               = libewald::kernels::simd::hn;
        using D                    = hn::CappedTag<Real, std::min(Order, 64 / sizeof(Real))>;
        constexpr auto width       = hn::MaxLanes(D{});
        constexpr auto derivatives = Map::max_order + 1;
        const D        d;
        const auto     lanes = hn::Lanes(d);
        for (std::size_t particle = 0; particle < positions.size(); ++particle)
        {
            const auto stencil =
                derivative_stencil<Map::max_order>(*this, cell, shape, positions[particle]);
            bool intersects = false;
            for (auto x : stencil.indices[0]) intersects |= x >= first_x && x < last_x;
            if (!intersects) continue;
            const auto source = sources[particle];
            const auto offsets =
                libewald::detail::logical_offsets<0, decltype(source)::rank>(source);
            // Apply the sparse source map and integration-by-parts parity once
            // per particle. Separable contractions then reuse its coefficients.
            Real coefficients[Map::output_components][derivatives][derivatives][derivatives]{};
            for (std::size_t t = 0; t < term_count; ++t)
            {
                const auto& term = terms[t];
                const auto& o    = term.orders;
                coefficients[term.output][o[0]][o[1]][o[2]] +=
                    differential_weight_sign<Real>(DifferentialSide::source, o) * term.coefficient *
                    source.data()[offsets[term.input]];
            }
            for (std::size_t x = 0; x < Order; ++x)
            {
                const auto ix = stencil.indices[0][x];
                if (ix < first_x || ix >= last_x) continue;
                for (std::size_t c = 0; c < Map::output_components; ++c)
                {
                    Real yz[derivatives][derivatives]{};
                    for (std::size_t dy = 0; dy < derivatives; ++dy)
                        for (std::size_t dz = 0; dy + dz < derivatives; ++dz)
                            for (std::size_t dx = 0; dx + dy + dz < derivatives; ++dx)
                                yz[dy][dz] +=
                                    coefficients[c][dx][dy][dz] * stencil.weights[0][dx][x];
                    for (std::size_t y = 0; y < Order; ++y)
                    {
                        Real row[derivatives]{};
                        for (std::size_t dz = 0; dz < derivatives; ++dz)
                            for (std::size_t dy = 0; dy + dz < derivatives; ++dy)
                                row[dz] += yz[dy][dz] * stencil.weights[1][dy][y];
                        auto* destination =
                            mesh.row_data((c * shape.x + ix) * shape.y + stencil.indices[1][y]);
                        for (std::size_t z = 0; z < Order; z += lanes)
                        {
                            const auto active = std::min(lanes, Order - z);
                            auto       value  = hn::Zero(d);
                            for (std::size_t dz = 0; dz < derivatives; ++dz)
                            {
                                std::array<Real, width> weights{};
                                for (std::size_t l = 0; l < active; ++l)
                                    weights[l] = stencil.weights[2][dz][z + l];
                                value = hn::Add(
                                    value,
                                    hn::Mul(hn::Set(d, row[dz]), hn::LoadU(d, weights.data())));
                            }
                            if (active == lanes && stencil.indices[2][z] + lanes <= shape.z)
                            {
                                auto* data =
                                    destination + stencil.indices[2][z] * mesh.value_stride();
                                if (mesh.value_stride() == 1)
                                    hn::StoreU(hn::Add(hn::LoadU(d, data), value), d, data);
                                else
                                {
                                    hn::Vec<D> real, imaginary;
                                    hn::LoadInterleaved2(d, data, real, imaginary);
                                    hn::StoreInterleaved2(hn::Add(real, value), imaginary, d, data);
                                }
                            }
                            else
                            {
                                std::array<Real, width> values;
                                hn::StoreU(value, d, values.data());
                                for (std::size_t l = 0; l < active; ++l)
                                    destination[stencil.indices[2][z + l] * mesh.value_stride()] +=
                                        values[l];
                            }
                        }
                    }
                }
            }
        }
    }

    /** @brief Gather differentiated weights with SIMD lanes along the z stencil.
     * Reuse each mesh load across the separable x/y derivative contractions,
     * then reduce z lanes and apply the prepared sparse map once per particle.
     * Both axis policies use this contraction for mesh differentiation. Maps
     * must already be prepared in grid coordinates; they may mix core channels
     * and contain duplicate terms. Partial and periodically wrapped rows never
     * read beyond the logical mesh or weight arrays.
     */
    template <class Map, bool Add = false, class Positions, class Mesh, class Results>
        requires(Order >= Map::max_order + 2)
    void gather_differential_batch(const PeriodicCell<Real>&      cell,
                                   GridShape                      shape,
                                   const typename Map::term_type* terms,
                                   std::size_t                    term_count,
                                   const Positions&               positions,
                                   const Mesh&                    mesh,
                                   Results&                       results,
                                   std::size_t                    first,
                                   std::size_t                    count) const
    {
        static_assert(Results::tensor_size == Map::output_components);
        namespace hn = libewald::kernels::simd::hn;
        // Differentiated gathering uses stencil lanes even for Axis::particles.
        using D                    = hn::CappedTag<Real, std::min(Order, 64 / sizeof(Real))>;
        constexpr auto width       = hn::MaxLanes(D{});
        constexpr auto derivatives = Map::max_order + 1;
        const D        d;
        const auto     lanes = hn::Lanes(d);
        for (auto particle = first; particle < first + count; ++particle)
        {
            const auto stencil =
                derivative_stencil<Map::max_order>(*this, cell, shape, positions[particle]);
            std::array<Real, Map::output_components> result{};
            for (std::size_t c = 0; c < Map::input_components; ++c)
            {
                Real values[derivatives][derivatives][derivatives]{};
                for (std::size_t z = 0; z < Order; z += lanes)
                {
                    const auto active = std::min(lanes, Order - z);
                    libewald::kernels::simd::VectorScratch<derivatives * derivatives, D> xy;
                    for (std::size_t dx = 0; dx < derivatives; ++dx)
                        for (std::size_t dy = 0; dx + dy < derivatives; ++dy)
                            xy.store(dx * derivatives + dy, hn::Zero(d));
                    for (std::size_t x = 0; x < Order; ++x)
                    {
                        libewald::kernels::simd::VectorScratch<derivatives, D> ys;
                        for (std::size_t dy = 0; dy < derivatives; ++dy) ys.store(dy, hn::Zero(d));
                        for (std::size_t y = 0; y < Order; ++y)
                        {
                            const auto row     = (c * shape.x + stencil.indices[0][x]) * shape.y +
                                                 stencil.indices[1][y];
                            auto       samples = hn::Zero(d);
                            if (active == lanes && stencil.indices[2][z] + lanes <= shape.z)
                                samples = load_row(d, mesh, row, shape.z, stencil.indices[2][z]);
                            else
                            {
                                std::array<Real, width> gathered{};
                                const auto data = libewald::mesh::mesh_row(mesh, row, shape.z);
                                for (std::size_t l = 0; l < active; ++l)
                                    gathered[l] = data(stencil.indices[2][z + l]);
                                samples = hn::LoadU(d, gathered.data());
                            }
                            for (std::size_t dy = 0; dy < derivatives; ++dy)
                                ys.store(dy,
                                         hn::Add(ys.load(dy),
                                                 hn::Mul(samples,
                                                         hn::Set(d, stencil.weights[1][dy][y]))));
                        }
                        for (std::size_t dx = 0; dx < derivatives; ++dx)
                            for (std::size_t dy = 0; dx + dy < derivatives; ++dy)
                            {
                                const auto index = dx * derivatives + dy;
                                xy.store(index,
                                         hn::Add(xy.load(index),
                                                 hn::Mul(ys.load(dy),
                                                         hn::Set(d, stencil.weights[0][dx][x]))));
                            }
                    }
                    for (std::size_t dz = 0; dz < derivatives; ++dz)
                    {
                        std::array<Real, width> weights{};
                        for (std::size_t l = 0; l < active; ++l)
                            weights[l] = stencil.weights[2][dz][z + l];
                        const auto wz = hn::LoadU(d, weights.data());
                        for (std::size_t dx = 0; dx + dz < derivatives; ++dx)
                            for (std::size_t dy = 0; dx + dy + dz < derivatives; ++dy)
                                values[dx][dy][dz] +=
                                    hn::ReduceSum(d, hn::Mul(xy.load(dx * derivatives + dy), wz));
                    }
                }
                for (std::size_t t = 0; t < term_count; ++t)
                {
                    const auto& term = terms[t];
                    if (term.input == c)
                        result[term.output] +=
                            term.coefficient *
                            values[term.orders[0]][term.orders[1]][term.orders[2]];
                }
            }
            for (std::size_t c = 0; c < Map::output_components; ++c)
                write<Add>(results[particle], c, result[c]);
        }
    }

    /// @brief Number of independent particles submitted to each host task.
    [[nodiscard]] std::size_t preferred_gather_batch_size() const noexcept { return 32; }

    /** @brief Interpolate a subrange, overwriting or adding to every result component.
     * Views cover the full particle field. Arbitrary valid tensor strides and
     * zero counts are supported; disjoint ranges may run concurrently.
     */
    template <bool Add = false, class Positions, class Mesh, class Results>
    void gather_batch(const PeriodicCell<Real>& cell,
                      GridShape                 shape,
                      const Positions&          positions,
                      const Mesh&               mesh,
                      Results&                  results,
                      std::size_t               first,
                      std::size_t               count) const
    {
        if constexpr (Axis == MeshSimdAxis::stencil)
            stencil_batch<Add>(cell, shape, positions, mesh, results, first, count);
        else
            particle_batch<Add>(cell, shape, positions, mesh, results, first, count);
    }
};
/** @brief Runtime spline-order selection with the same optional SIMD gather.
 * Order selection happens once per batch, outside the interpolation loops.
 */
template <std::floating_point Real = double, MeshSimdAxis Axis = MeshSimdAxis::stencil>
class SimdDynamicBSplineInterpolation : public DynamicBSplineInterpolation<Real>
{
   public:
    using DynamicBSplineInterpolation<Real>::DynamicBSplineInterpolation;
    using dispatched_interpolation = SimdDynamicBSplineInterpolation;
    [[nodiscard]] std::size_t preferred_gather_batch_size() const noexcept { return 32; }
    /// @brief Select the fixed differentiated assignment once per owned slab.
    template <class Map, class Positions, class Sources, class Mesh>
    void scatter_differential_slab(const PeriodicCell<Real>&      cell,
                                   GridShape                      shape,
                                   const typename Map::term_type* terms,
                                   std::size_t                    term_count,
                                   const Positions&               positions,
                                   const Sources&                 sources,
                                   Mesh                           mesh,
                                   std::size_t                    first_x,
                                   std::size_t                    last_x) const
    {
        this->visit(
            [&](const auto& fixed)
            {
                using Fixed = std::remove_cvref_t<decltype(fixed)>;
                if constexpr (Fixed::order >= Map::max_order + 2)
                    SimdBSplineMeshInterpolation<Fixed::order, Real, Axis>{}
                        .template scatter_differential_slab<Map>(cell,
                                                                 shape,
                                                                 terms,
                                                                 term_count,
                                                                 positions,
                                                                 sources,
                                                                 mesh,
                                                                 first_x,
                                                                 last_x);
                else
                    throw std::invalid_argument(
                        "Spline order must be at least derivative order plus two");
            });
    }
    /// @brief Dispatch differentiated SIMD gathering once per host batch.
    template <class Map, bool Add = false, class Positions, class Mesh, class Results>
    void gather_differential_batch(const PeriodicCell<Real>&      cell,
                                   GridShape                      shape,
                                   const typename Map::term_type* terms,
                                   std::size_t                    term_count,
                                   const Positions&               positions,
                                   const Mesh&                    mesh,
                                   Results&                       results,
                                   std::size_t                    first,
                                   std::size_t                    count) const
    {
        this->visit(
            [&](const auto& fixed)
            {
                using Fixed = std::remove_cvref_t<decltype(fixed)>;
                if constexpr (Fixed::order >= Map::max_order + 2)
                    SimdBSplineMeshInterpolation<Fixed::order, Real, Axis>{}
                        .template gather_differential_batch<Map, Add>(
                            cell, shape, terms, term_count, positions, mesh, results, first, count);
                else
                    throw std::invalid_argument(
                        "Spline order must be at least derivative order plus two");
            });
    }
    template <bool Add = false, class Positions, class Mesh, class Results>
    void gather_batch(const PeriodicCell<Real>& cell,
                      GridShape                 shape,
                      const Positions&          positions,
                      const Mesh&               mesh,
                      Results&                  results,
                      std::size_t               first,
                      std::size_t               count) const
    {
        this->visit(
            [&](const auto& fixed)
            {
                using Fixed = std::remove_cvref_t<decltype(fixed)>;
                SimdBSplineMeshInterpolation<Fixed::order, Real, Axis>{}.template gather_batch<Add>(
                    cell, shape, positions, mesh, results, first, count);
            });
    }
};
}  // namespace libewald::mesh
// Preserve the established application-facing names.
namespace libewald
{
using mesh::MeshSimdAxis;
using mesh::SimdBSplineMeshInterpolation;
using mesh::SimdDynamicBSplineInterpolation;
}  // namespace libewald
