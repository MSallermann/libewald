#pragma once

/** @file ewald/mesh/simd/interpolation.hpp
 * @brief Optional Highway mesh-to-particle interpolation.
 */
#include <libewald/detail/simd/batch.hpp>
#include <libewald/ewald/mesh/dynamic_interpolation.hpp>
#include <libewald/ewald/mesh/fft.hpp>
#include <libewald/ewald/mesh/interpolation.hpp>

namespace libewald
{
/// @brief Independent dimensions along which mesh interpolation can use SIMD.
enum class MeshSimdAxis
{
    stencil,
    particles
};

/** @brief B-spline assignment with optional host SIMD interpolation.
 * SIMD lanes contain scalar mesh samples, never tensor-valued SIMD elements.
 * Assignment and the Fourier window are inherited from the ordinary policy.
 * Both algorithms reuse a particle's stencil across all result components.
 */
template <std::size_t         Order = 4,
          std::floating_point Real  = double,
          MeshSimdAxis        Axis  = MeshSimdAxis::stencil>
class SimdBSplineMeshInterpolation : public BSplineMeshInterpolation<Order, Real>
{
    using Base = BSplineMeshInterpolation<Order, Real>;
    using Tag  = detail::simd::hn::CappedTag<
        Real,
        Axis == MeshSimdAxis::stencil ? std::min(Order, 64 / sizeof(Real)) : 64 / sizeof(Real)>;
    static constexpr auto capacity = detail::simd::hn::MaxLanes(Tag{});

    template <class Mesh>
    HWY_INLINE static auto load_row(Tag d, const Mesh& mesh, std::size_t first)
    {
        namespace hn = detail::simd::hn;
        if constexpr (std::same_as<std::remove_cvref_t<Mesh>, ComplexView<Real>> ||
                      std::same_as<std::remove_cvref_t<Mesh>, ComplexView<const Real>>)
        {
            hn::Vec<Tag> real, imaginary;
            hn::LoadInterleaved2(d, mesh.data() + 2 * first, real, imaginary);
            return real;
        }
        else if constexpr (std::same_as<std::remove_cvref_t<Mesh>, SpatialView<Real>> ||
                           std::same_as<std::remove_cvref_t<Mesh>, SpatialView<const Real>>)
        {
            if (mesh.value_stride() == 1) return hn::LoadU(d, &mesh.real(first));
            hn::Vec<Tag> real, imaginary;
            hn::LoadInterleaved2(d, &mesh.real(first), real, imaginary);
            return real;
        }
        else
        {
            std::array<Real, capacity> values;
            for (std::size_t l = 0; l < hn::Lanes(d); ++l) values[l] = mesh.real(first + l);
            return hn::LoadU(d, values.data());
        }
    }

    template <bool Add, class Result>
    HWY_INLINE static void write(Result result, std::size_t component, Real value)
    {
        const auto offsets = detail::logical_offsets<0, Result::rank>(result);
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
        namespace hn = detail::simd::hn;
        const Tag  d;
        const auto lanes  = hn::Lanes(d);
        const auto points = shape.point_count();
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
                            const auto base =
                                c * points +
                                (stencil.indices[0][x] * shape.y + stencil.indices[1][y]) * shape.z;
                            auto values = hn::Zero(d);
                            if (stencil.indices[2][z] + lanes <= shape.z)
                                values = load_row(d, mesh, base + stencil.indices[2][z]);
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
                            const auto base =
                                c * points +
                                (stencil.indices[0][x] * shape.y + stencil.indices[1][y]) * shape.z;
                            y_sum +=
                                stencil.weights[1][y] * mesh.real(base + stencil.indices[2][z]);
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
        namespace hn = detail::simd::hn;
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
            detail::gather_particle<Add>(static_cast<const Base&>(*this),
                                         cell,
                                         shape,
                                         points,
                                         positions[particle],
                                         mesh,
                                         results[particle]);
    }

   public:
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
    [[nodiscard]] std::size_t preferred_gather_batch_size() const noexcept { return 32; }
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
}  // namespace libewald
