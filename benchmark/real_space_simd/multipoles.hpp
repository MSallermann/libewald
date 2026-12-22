#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <libewald/ewald/summation/real_space.hpp>
#include <libewald/kernels/simd/multipole.hpp>
#include <random>
#include <stdexcept>
#include <vector>

namespace real_space_simd
{
using namespace libewald;

template <class Kernel>
struct ScalarTile : Kernel
{
    using Tile = RealSpaceTile<typename Kernel::coordinate_type,
                               typename Kernel::source_type,
                               typename Kernel::result_type>;
    using Kernel::Kernel;
    std::size_t preferred_real_space_tile_size() const noexcept { return 32; }
    void        evaluate_real_space_tile(const Tile& tile) const
    {
        const auto components = libewald::kernels::simd::component_spans(tile.results);
        for (std::size_t i = 0; i < tile.size(); ++i)
        {
            typename Kernel::coordinate_type position;
            for (std::size_t a = 0; a < 3; ++a) position(a) = tile.displacements(i, a);
            const auto value = this->evaluate_real_space(position, tile.sources[i]);
            for (std::size_t c = 0; c < components.size(); ++c) components[c][i] = value.data()[c];
        }
    }
};

template <class Field>
double relative_error(const Field& actual, const Field& reference)
{
    double error = 0, norm = 0;
    for (std::size_t i = 0; i < actual.size(); ++i)
        for (std::size_t c = 0; c < Field::tensor_size; ++c)
        {
            const double a = actual[i].data()[c], b = reference[i].data()[c];
            if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("Nonfinite field");
            error = std::max(error, std::abs(a - b));
            norm  = std::max(norm, std::abs(b));
        }
    return error / std::max(norm, 1e-30);
}

// Packed pairs isolate arithmetic; traversal includes geometry, packing and sums.
// Both use deterministic inputs; setup and neighbor construction are not timed.
template <class Scalar, class Simd>
void run(const char* representation, std::size_t count, std::size_t threads)
{
    using Real                                         = typename Scalar::scalar_type;
    constexpr std::size_t                    tile_size = 32;
    const Real                               alpha = Real(.7), cutoff = Real(3);
    const Scalar                             scalar_kernel(alpha);
    const ScalarTile<Scalar>                 tile_kernel(alpha);
    const Simd                               simd_kernel(alpha, tile_size);
    const OpenMPExecutor                     executor(threads);
    typename PeriodicCell<Real>::matrix_type lattice;
    const Real                               side = std::cbrt(Real(count) / Real(.5));
    lattice(0, 0) = lattice(1, 1) = lattice(2, 2) = side;
    const PeriodicCell<Real>                                           cell(lattice);
    TensorField<Real, 3>                                               positions(count);
    libewald::detail::field_for_tensor_t<typename Scalar::source_type> sources(count);
    using Field = libewald::detail::field_for_tensor_t<typename Scalar::result_type>;
    Field                                scalar(count), tiled(count), vectorized(count);
    std::mt19937                         generator(2026);
    std::uniform_real_distribution<Real> uniform(Real(0), Real(1));
    for (std::size_t i = 0; i < count; ++i)
    {
        for (std::size_t a = 0; a < 3; ++a) positions(i, a) = side * uniform(generator);
        for (std::size_t c = 0; c < Scalar::source_type::size; ++c)
            sources[i].data()[c] = Real(2) * uniform(generator) - Real(1);
    }
    VerletNeighborList<Real> neighbors;
    neighbors.rebuild(cell, positions, cutoff, Real(.3), executor);
    const auto traversal = [&](const auto& kernel, auto& result)
    {
        evaluate_real_space_into(
            cell, kernel, cutoff, positions, sources, result.view(), neighbors.view(), executor);
    };
    const auto measure = [&](const char* stage, const auto& a, const auto& b, const auto& c)
    {
        a();
        b();
        c();
        std::array<std::vector<double>, 3> times;
        for (std::size_t repeat = 0; repeat < 7; ++repeat)
            for (std::size_t step = 0; step < 3; ++step)
            {
                const auto variant = (repeat + step) % 3;
                const auto start   = std::chrono::steady_clock::now();
                for (int iteration = 0; iteration < 3; ++iteration)
                {
                    if (variant == 0)
                        a();
                    else if (variant == 1)
                        b();
                    else
                        c();
                }
                times[variant].push_back(
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                        .count() /
                    3);
            }
        const std::array errors{
            0., relative_error(tiled, scalar), relative_error(vectorized, scalar)};
        const double tolerance = std::is_same_v<Real, float> ? 2e-5 : 5e-14;
        if (errors[1] > tolerance || errors[2] > tolerance)
            throw std::runtime_error("SIMD differs from scalar reference");
        constexpr std::array names{"scalar", "tile_scalar", "tile_simd"};
        for (std::size_t method = 0; method < 3; ++method)
        {
            auto& samples = times[method];
            std::sort(samples.begin(), samples.end());
            std::cout << (std::is_same_v<Real, float> ? "float" : "double") << ',' << representation
                      << ',' << Scalar::multipole_order << ',' << Scalar::derivative_order << ','
                      << stage << ',' << count << ',' << tile_size << ',' << threads << ','
                      << Simd::vector_width() << ',' << names[method] << ','
                      << samples[samples.size() / 2] << ',' << errors[method] << '\n';
        }
    };
    measure(
        "traversal",
        [&] { traversal(scalar_kernel, scalar); },
        [&] { traversal(tile_kernel, tiled); },
        [&] { traversal(simd_kernel, vectorized); });

    libewald::summation::RealSpaceTileField<typename Scalar::coordinate_type> packed_r(count);
    libewald::summation::RealSpaceTileField<typename Scalar::source_type>     packed_q(count);
    libewald::summation::RealSpaceTileField<typename Scalar::result_type>     packed_out(count);
    auto       r              = packed_r.view(count);
    auto       q              = packed_q.view(count);
    auto       out            = packed_out.view(count);
    const auto q_components   = libewald::kernels::simd::component_spans(q);
    const auto out_components = libewald::kernels::simd::component_spans(out);
    for (std::size_t i = 0; i < count; ++i)
    {
        for (std::size_t a = 0; a < 3; ++a) r(i, a) = Real(.1) + uniform(generator);
        for (std::size_t c = 0; c < Scalar::source_type::size; ++c)
            q_components[c][i] = sources[i].data()[c];
    }
    const auto pairs_scalar = [&]
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            typename Scalar::coordinate_type position;
            for (std::size_t a = 0; a < 3; ++a) position(a) = r(i, a);
            const auto value = scalar_kernel.evaluate_real_space(position, q[i]);
            for (std::size_t c = 0; c < Scalar::result_type::size; ++c)
                scalar[i].data()[c] = value.data()[c];
        }
    };
    const auto pairs_tile = [&](const auto& kernel, auto& result)
    {
        for (std::size_t first = 0; first < count; first += tile_size)
        {
            const auto active = std::min(tile_size, count - first);
            libewald::detail::evaluate_real_space_tile(
                kernel,
                libewald::detail::const_field_view_for_tensor_t<typename Scalar::coordinate_type>(
                    r.data() + first, active, r.strides()),
                libewald::detail::const_field_view_for_tensor_t<typename Scalar::source_type>(
                    q.data() + first, active, q.strides()),
                libewald::detail::field_view_for_tensor_t<typename Scalar::result_type>(
                    out.data() + first, active, out.strides()));
        }
        for (std::size_t i = 0; i < count; ++i)
            for (std::size_t c = 0; c < Scalar::result_type::size; ++c)
                result[i].data()[c] = out_components[c][i];
    };
    measure(
        "packed_pairs",
        pairs_scalar,
        [&] { pairs_tile(tile_kernel, tiled); },
        [&] { pairs_tile(simd_kernel, vectorized); });
}

template <std::size_t Rank>
void run_rank(std::size_t threads, std::size_t only_count)
{
    for (std::size_t count : {256u, 1024u, 4096u})
    {
        if (only_count != 0 && only_count != count) continue;
        const auto run_precision = [&]<class Real>()
        {
            run<CartesianMultipoleKernel<Rank, 0, Real>,
                SimdCartesianMultipoleKernel<Rank, 0, Real>>("cartesian", count, threads);
            run<SymmetricMultipoleKernel<Rank, 0, Real>,
                SimdSymmetricMultipoleKernel<Rank, 0, Real>>("symmetric", count, threads);
            run<TesseralMultipoleKernel<Rank, 0, Real>, SimdTesseralMultipoleKernel<Rank, 0, Real>>(
                "tesseral", count, threads);
        };
        run_precision.template operator()<double>();
        run_precision.template operator()<float>();
    }
}
}  // namespace real_space_simd
