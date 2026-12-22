/** Optional real-space tiling experiment.
 * Compare single-pair evaluation, scalar tiles, and SIMD tiles. Neighbor
 * construction is outside timing; worker scratch allocation and pair gathering
 * are included in traversal timing. Pair timing uses already packed inputs.
 * Compile with the same target flags for all three variants (see README).
 */
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <libewald/ewald/summation/real_space.hpp>
#include <libewald/kernels/simd/coulomb_potential.hpp>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace
{
using namespace libewald;
using Clock = std::chrono::steady_clock;

// Control: the same tiling and packing, with ordinary scalar kernel calls.
template <class Real>
struct ScalarTile : CoulombPotentialKernel<Real>
{
    using Base = CoulombPotentialKernel<Real>;
    using Tile = RealSpaceTile<typename Base::coordinate_type,
                               typename Base::source_type,
                               typename Base::result_type>;
    std::size_t tile_size;
    ScalarTile(Real alpha, std::size_t tile_size) : Base(alpha), tile_size(tile_size) {}
    std::size_t preferred_real_space_tile_size() const noexcept { return tile_size; }
    void        evaluate_real_space_tile(const Tile& tile) const
    {
        for (std::size_t i = 0; i < tile.size(); ++i)
        {
            Tensor<Real, 3> displacement;
            for (std::size_t axis = 0; axis < 3; ++axis)
                displacement(axis) = tile.displacements(i, axis);
            const auto value = this->evaluate_real_space(displacement, tile.sources[i]);
            libewald::detail::write_kernel_output(tile.results[i], value);
        }
    }
};

template <class Real>
double relative_error(const TensorField<Real>& actual, const TensorField<Real>& expected)
{
    double error = 0, norm = 0;
    for (std::size_t i = 0; i < actual.size(); ++i)
    {
        error = std::max(error, std::abs(double(actual(i)) - double(expected(i))));
        norm  = std::max(norm, std::abs(double(expected(i))));
    }
    return error / std::max(norm, 1e-30);
}

template <class Real>
void run(std::size_t count, std::size_t tile_size, std::size_t threads)
{
    const Real alpha = Real(0.7), cutoff = Real(3);
    // Fixed density; reproducible positions and charges for all variants.
    const Real                               side = std::cbrt(Real(count) / Real(0.5));
    typename PeriodicCell<Real>::matrix_type lattice;
    lattice(0, 0) = lattice(1, 1) = lattice(2, 2) = side;
    const PeriodicCell<Real>             cell(lattice);
    std::mt19937                         generator(2026);
    std::uniform_real_distribution<Real> uniform(Real(0), Real(1));
    TensorField<Real, 3>                 positions(count);
    TensorField<Real>                    sources(count), scalar(count), tiled(count), simd(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        for (std::size_t axis = 0; axis < 3; ++axis) positions(i, axis) = side * uniform(generator);
        sources(i) = Real(2) * uniform(generator) - Real(1);
    }
    const CoulombPotentialKernel<Real>     scalar_kernel(alpha);
    const ScalarTile<Real>                 tile_kernel(alpha, tile_size);
    const SimdCoulombPotentialKernel<Real> simd_kernel(alpha, tile_size);
    const OpenMPExecutor                   executor(threads);
    VerletNeighborList<Real>               neighbors;
    neighbors.rebuild(cell, positions, cutoff, Real(0.3), executor);
    const auto evaluate = [&](const auto& kernel, auto& out)
    {
        evaluate_real_space_into(
            cell, kernel, cutoff, positions, sources, out.view(), neighbors.view(), executor);
    };
    const auto scalar_run = [&] { evaluate(scalar_kernel, scalar); };
    const auto tile_run   = [&] { evaluate(tile_kernel, tiled); };
    const auto simd_run   = [&] { evaluate(simd_kernel, simd); };

    const auto measure = [&](std::string_view stage, const auto& a, const auto& b, const auto& c)
    {
        a();
        b();
        c();
        std::array<std::vector<double>, 3> times;
        // Rotate ordering to reduce temperature/frequency bias. Each sample
        // repeats short work enough to reduce timer noise.
        for (std::size_t repeat = 0; repeat < 15; ++repeat)
            for (std::size_t step = 0; step < 3; ++step)
            {
                const auto variant = (repeat + step) % 3;
                const auto start   = Clock::now();
                for (int iteration = 0; iteration < 10; ++iteration)
                {
                    if (variant == 0)
                        a();
                    else if (variant == 1)
                        b();
                    else
                        c();
                }
                times[variant].push_back(
                    std::chrono::duration<double>(Clock::now() - start).count() / 10);
            }
        const auto tile_error = relative_error(tiled, scalar);
        const auto simd_error = relative_error(simd, scalar);
        const auto tolerance  = std::is_same_v<Real, float> ? 3e-6 : 3e-14;
        if (tile_error > tolerance || simd_error > tolerance)
            throw std::runtime_error("Tile result differs from scalar reference");
        constexpr std::array names{"scalar", "tile_scalar", "tile_simd"};
        for (std::size_t variant = 0; variant < 3; ++variant)
        {
            auto& samples = times[variant];
            std::sort(samples.begin(), samples.end());
            std::cout << (std::is_same_v<Real, float> ? "float" : "double") << ',' << stage << ','
                      << count << ',' << tile_size << ',' << threads << ','
                      << simd_kernel.vector_width() << ',' << names[variant] << ','
                      << samples[samples.size() / 2] << ','
                      << (variant == 0   ? 0
                          : variant == 1 ? tile_error
                                         : simd_error)
                      << '\n';
        }
    };
    measure("traversal", scalar_run, tile_run, simd_run);

    // Already packed independent pairs: isolate kernel work from gathering.
    std::vector<Real>        packed(3 * count);
    TensorFieldView<Real, 3> r(packed.data(), count, {1, static_cast<std::ptrdiff_t>(count)});
    for (std::size_t i = 0; i < count; ++i)
        for (std::size_t axis = 0; axis < 3; ++axis) r(i, axis) = Real(0.1) + uniform(generator);
    const auto pair_scalar = [&]
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            Tensor<Real, 3> displacement;
            for (std::size_t axis = 0; axis < 3; ++axis) displacement(axis) = r(i, axis);
            scalar(i) = scalar_kernel.evaluate_real_space(displacement, sources[i])();
        }
    };
    const auto pair_tile = [&](const auto& kernel, auto& out)
    {
        for (std::size_t first = 0; first < count; first += tile_size)
        {
            const auto active = std::min(tile_size, count - first);
            libewald::detail::evaluate_real_space_tile(
                kernel,
                TensorFieldView<const Real, 3>(packed.data() + first, active, r.strides()),
                TensorFieldView<const Real>(sources.data() + first, active),
                TensorFieldView<Real>(out.data() + first, active));
        }
    };
    measure(
        "packed_pairs",
        pair_scalar,
        [&] { pair_tile(tile_kernel, tiled); },
        [&] { pair_tile(simd_kernel, simd); });
}
}  // namespace

int main(int argc, char** argv)
{
    const std::size_t threads = argc > 1 ? std::stoul(argv[1]) : 1;
    std::cout << std::setprecision(10)
              << "precision,stage,sources,tile_size,traversal_threads,vector_width,method,seconds,"
                 "relative_"
                 "max_error\n";
    for (const auto count : {256u, 1024u, 4096u})
        for (const auto tile_size : {8u, 32u, 128u})
        {
            run<double>(count, tile_size, threads);
            run<float>(count, tile_size, threads);
        }
}
