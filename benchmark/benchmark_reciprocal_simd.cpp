/** Compare cached scalar and SIMD reciprocal maps over component-major modes.
 * Setup, coefficient preparation, FFTs and particle interpolation are excluded.
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/simd/multipole.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using namespace libewald;

template <class Scalar, class Simd>
void measure(const char*   representation,
             std::size_t   count,
             const Scalar& scalar,
             const Simd&   simd,
             std::size_t   rank,
             std::size_t   derivative_order,
             bool          sparse)
{
    using Real      = typename Scalar::source_type::value_type;
    using Source    = typename Scalar::source_type;
    using Result    = typename Scalar::result_type;
    using ScalarMap = libewald::detail::prepared_reciprocal_operator_t<Scalar>;
    using SimdMap   = libewald::detail::prepared_reciprocal_operator_t<Simd>;
    std::vector<ScalarMap>           scalar_maps;
    std::vector<SimdMap>             simd_maps;
    std::vector<Real>                scales(count), input(2 * Source::size * count);
    std::array<std::vector<Real>, 2> output;
    for (auto& values : output) values.resize(2 * Result::size * count);
    std::mt19937                         generator(2026);
    std::uniform_real_distribution<Real> uniform(Real(-1), Real(1));
    for (std::size_t mode = 0; mode < count; ++mode)
    {
        typename Scalar::coordinate_type k;
        k(0) = uniform(generator);
        k(1) = uniform(generator);
        k(2) = Real(1.2) + uniform(generator);
        scalar_maps.push_back(scalar.prepare_reciprocal_space(k));
        simd_maps.push_back(simd.prepare_reciprocal_space(k));
        const bool active = sparse ? mode % 64 < 16 : mode % 7 != 0;
        scales[mode]      = active ? Real(.01) : Real(0);
    }
    for (auto& value : input) value = uniform(generator);
    const auto batch = SimdMap::prepare_batch(simd_maps, scales);
    // The prepared evaluator discards the original maps after packing them.
    std::vector<SimdMap>{}.swap(simd_maps);
    const auto                                   pitch = static_cast<std::ptrdiff_t>(2 * count);
    TensorFieldView<const Real, 2, Source::size> in(input.data(), count, {2, 1, pitch});
    TensorFieldView<Real, 2, Result::size>       scalar_out(output[0].data(), count, {2, 1, pitch});
    TensorFieldView<Real, 2, Result::size>       simd_out(output[1].data(), count, {2, 1, pitch});
    const auto                                   evaluate_scalar = [&]
    {
        for (std::size_t mode = 0; mode < count; ++mode)
        {
            SplitComplexOperator<Result> result{};
            if (scales[mode] != Real(0))
            {
                Source real, imaginary;
                for (std::size_t c = 0; c < Source::size; ++c)
                {
                    real.data()[c]      = in(mode, 0, c);
                    imaginary.data()[c] = in(mode, 1, c);
                }
                result = scalar_maps[mode].apply(real, imaginary);
            }
            for (std::size_t c = 0; c < Result::size; ++c)
            {
                scalar_out(mode, 0, c) = scales[mode] * result.real.data()[c];
                scalar_out(mode, 1, c) = scales[mode] * result.imaginary.data()[c];
            }
        }
    };
    const auto evaluate_simd = [&]
    {
        constexpr std::size_t chunk = 128;
        for (std::size_t first = 0; first < count; first += chunk)
            batch.apply(first, std::min(chunk, count - first), in, simd_out);
    };
    evaluate_scalar();
    evaluate_simd();
    double difference = 0, norm = 0;
    for (std::size_t i = 0; i < output[0].size(); ++i)
    {
        if (!std::isfinite(output[1][i])) throw std::runtime_error("Nonfinite reciprocal result");
        difference = std::max(difference, std::abs(double(output[1][i]) - double(output[0][i])));
        norm       = std::max(norm, std::abs(double(output[0][i])));
    }
    const auto error = difference / std::max(norm, 1e-30);
    if (error > (sizeof(Real) == 4 ? 2e-5 : 1e-13))
        throw std::runtime_error("Reciprocal SIMD differs from scalar reference");
    const auto evaluate = [&](std::size_t method)
    {
        if (method == 0)
            evaluate_scalar();
        else
            evaluate_simd();
        // Prevent stores from being elided or merged across repeated evaluations.
        std::atomic_signal_fence(std::memory_order_seq_cst);
    };
    std::array<std::size_t, 2> iterations{1, 1};
    for (std::size_t method = 0; method < 2; ++method)
    {
        for (;;)
        {
            const auto start = std::chrono::steady_clock::now();
            for (std::size_t i = 0; i < iterations[method]; ++i) evaluate(method);
            const auto elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            if (elapsed >= .005) break;
            iterations[method] *= 2;
        }
    }
    std::array<std::vector<double>, 2> times;
    for (std::size_t sample = 0; sample < 7; ++sample)
        for (std::size_t step = 0; step < 2; ++step)
        {
            const auto method = (sample + step) % 2;
            const auto start  = std::chrono::steady_clock::now();
            for (std::size_t iteration = 0; iteration < iterations[method]; ++iteration)
                evaluate(method);
            times[method].push_back(
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() /
                iterations[method]);
        }
    double checksum = 0;
    for (const auto& values : output)
        for (const auto value : values) checksum += double(value);
    if (!std::isfinite(checksum)) throw std::runtime_error("Nonfinite timed output");
    for (std::size_t method = 0; method < 2; ++method)
    {
        auto& samples = times[method];
        std::sort(samples.begin(), samples.end());
        std::cout << (sizeof(Real) == 4 ? "float" : "double") << ',' << representation << ','
                  << rank << ',' << derivative_order << ',' << count << ','
                  << (sparse ? "sparse" : "dense") << ',' << (method == 0 ? "scalar" : "simd")
                  << ',' << samples[samples.size() / 2] << ',' << (method == 0 ? 0 : error) << '\n';
    }
}

template <template <std::size_t, std::size_t, class> class Scalar,
          template <std::size_t, std::size_t, class> class Simd,
          class Real>
void run(const char* representation, std::size_t count, bool sparse)
{
    constexpr std::size_t       rank = 5;
    const Scalar<rank, 0, Real> scalar(Real(.7));
    const Simd<rank, 0, Real>   simd(Real(.7));
    measure(representation, count, scalar, simd, rank, 0, sparse);
    measure(representation,
            count,
            SpatialDerivativeBundle<Scalar<rank, 0, Real>, 2>(scalar),
            SpatialDerivativeBundle<Simd<rank, 0, Real>, 2>(simd),
            rank,
            2,
            sparse);
}
}  // namespace

int main(int argc, char** argv)
{
    const auto only_count = argc > 1 ? std::stoul(argv[1]) : 0;
    std::cout << std::setprecision(12)
              << "precision,representation,rank,bundle_order,modes,mode_layout,method,seconds,"
                 "relative_max_error\n";
    for (std::size_t count : {256u, 4096u, 32768u})
    {
        if (only_count != 0 && only_count != count) continue;
        for (bool sparse : {false, true})
        {
            const auto precision = [&]<class Real>()
            {
                run<CartesianMultipoleKernel, SimdCartesianMultipoleKernel, Real>(
                    "cartesian", count, sparse);
                run<SymmetricMultipoleKernel, SimdSymmetricMultipoleKernel, Real>(
                    "symmetric", count, sparse);
                run<TesseralMultipoleKernel, SimdTesseralMultipoleKernel, Real>(
                    "tesseral", count, sparse);
            };
            precision.template operator()<double>();
            precision.template operator()<float>();
        }
    }
}
