// Charge-only potential + gradient: compare explicit Highway kernels/interpolation
// with the ordinary optimized implementation under each PME differentiation mode.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/mesh/simd/interpolation.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/simd/multipole.hpp>
#include <random>
#include <string>
#include <vector>

using namespace libewald;
volatile double charge_checksum;

// Keep differentiated SIMD gathering while disabling the optional assignment
// hook, so this control isolates the assignment change in the same executable.
struct GatherOnlyInterpolation : SimdBSplineMeshInterpolation<4, double>
{
    template <class Map, class... Args>
    void scatter_differential_slab(Args&&...) const = delete;
};

template <class Function>
double measure_ms(Function&& run, std::size_t repetitions)
{
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < repetitions; ++i)
    {
        run();
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

void benchmark(std::size_t         count,
               std::size_t         threads,
               FftTransform        transform,
               MeshDifferentiation differentiation,
               int                 trial)
{
    using Base              = SymmetricMultipoleKernel<0, 0, double>;
    using SimdBase          = SimdSymmetricMultipoleKernel<0, 0, double>;
    using Kernel            = SpatialDerivativeBundle<Base, 1>;
    using SimdKernel        = SpatialDerivativeBundle<SimdBase, 1>;
    using Interpolation     = BSplineMeshInterpolation<4, double>;
    using SimdInterpolation = SimdBSplineMeshInterpolation<4, double>;
    const Kernel         kernel(Base(.7));
    const SimdKernel     simd_kernel(SimdBase(.7));
    const double         side = std::cbrt(count / .5);
    Tensor<double, 3, 3> lattice;
    lattice(0, 0) = lattice(1, 1) = lattice(2, 2) = side;
    const PeriodicCell                                                       cell(lattice);
    const OpenMPExecutor                                                     executor(threads);
    TensorField<double, 3>                                                   positions(count);
    libewald::detail::field_for_tensor_t<Kernel::source_type>                sources(count);
    std::array<libewald::detail::field_for_tensor_t<Kernel::result_type>, 4> results{
        libewald::detail::field_for_tensor_t<Kernel::result_type>(count),
        libewald::detail::field_for_tensor_t<Kernel::result_type>(count),
        libewald::detail::field_for_tensor_t<Kernel::result_type>(count),
        libewald::detail::field_for_tensor_t<Kernel::result_type>(count)};
    std::mt19937                           generator(2026);
    std::uniform_real_distribution<double> uniform(0, 1);
    for (std::size_t i = 0; i < count; ++i)
    {
        for (std::size_t a = 0; a < 3; ++a) positions(i, a) = side * uniform(generator);
        sources[i].data()[0] = i % 2 ? -1. : 1.;
    }
    VerletNeighborList<double, OpenMPExecutor> neighbors;
    neighbors.rebuild(cell, positions.view(), 3., .3, executor);
    std::size_t candidates = 0;
    for (std::size_t i = 0; i < count; ++i) candidates += neighbors.neighbors(i).size();
    const auto make_plan = [&]<class K, class I>(const K& k, I interpolation)
    {
        return PreparedPlan(
            cell,
            ParticleMeshParameters<double>{{32, 32, 32}, {3., 2.5}, differentiation},
            std::vector<FieldKernel<double, OpenMPExecutor, I>>{k},
            FftwBackend<double>(1, transform),
            interpolation,
            executor);
    };
    auto                           scalar_plan = make_plan(kernel, Interpolation{});
    auto                           kernel_plan = make_plan(simd_kernel, Interpolation{});
    auto                           gather_plan = make_plan(simd_kernel, GatherOnlyInterpolation{});
    auto                           simd_plan   = make_plan(simd_kernel, SimdInterpolation{});
    auto                           scalar_work = scalar_plan.make_workspace(executor);
    auto                           kernel_work = kernel_plan.make_workspace(executor);
    auto                           gather_work = gather_plan.make_workspace(executor);
    auto                           simd_work   = simd_plan.make_workspace(executor);
    Kernel::zero_mode_context_type context;
    context.volume = cell.volume();
    const auto run = [&](int variant, EwaldStage stage)
    {
        const std::array outputs{FieldOutput<double>{results[variant].view(), context}};
        if (variant == 0)
            scalar_plan.evaluate_into(positions.view(),
                                      sources.view(),
                                      outputs,
                                      scalar_work,
                                      neighbors.view(),
                                      executor,
                                      stage);
        else if (variant == 1)
            kernel_plan.evaluate_into(positions.view(),
                                      sources.view(),
                                      outputs,
                                      kernel_work,
                                      neighbors.view(),
                                      executor,
                                      stage);
        else if (variant == 2)
            gather_plan.evaluate_into(positions.view(),
                                      sources.view(),
                                      outputs,
                                      gather_work,
                                      neighbors.view(),
                                      executor,
                                      stage);
        else
            simd_plan.evaluate_into(positions.view(),
                                    sources.view(),
                                    outputs,
                                    simd_work,
                                    neighbors.view(),
                                    executor,
                                    stage);
    };
    const std::array stages{
        EwaldStage::real_space, EwaldStage::reciprocal_space, EwaldStage::complete};
    const std::array stage_names{"real_space", "reciprocal", "complete"};
    const std::array variant_names{"scalar", "simd_kernel", "simd_gather", "simd"};
    for (std::size_t part = 0; part < stages.size(); ++part)
    {
        for (int warmup = 0; warmup < 2; ++warmup)
            for (int v = 0; v < 4; ++v) run(v, stages[part]);
        std::array<double, 4> error{};
        for (int v = 1; v < 4; ++v)
            for (std::size_t i = 0; i < count; ++i)
                for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                {
                    const double a = results[0][i].data()[c], b = results[v][i].data()[c];
                    if (!std::isfinite(a) || !std::isfinite(b))
                        throw std::runtime_error("Nonfinite charge PME result");
                    error[v] = std::max(error[v], std::abs(a - b) / std::max(1., std::abs(a)));
                }
        if (*std::max_element(error.begin(), error.end()) > 2e-11)
            throw std::runtime_error("Scalar/SIMD charge PME results disagree");
        std::size_t repetitions = 1;
        while (measure_ms([&] { run(0, stages[part]); }, repetitions) < 10.) repetitions *= 2;
        for (int sample = 0; sample < 7; ++sample)
            for (int turn = 0; turn < 4; ++turn)
            {
                const int    v = (sample + turn + trial) % 4;
                const double ms =
                    measure_ms([&] { run(v, stages[part]); }, repetitions) / repetitions;
                double sum = 0;
                for (std::size_t i = 0; i < count; ++i)
                    for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                        sum += results[v][i].data()[c];
                charge_checksum = sum;
                std::cout << trial << ',' << count << ',' << threads << ','
                          << (transform == FftTransform::real ? "real" : "complex") << ','
                          << (differentiation == MeshDifferentiation::spectral ? "spectral"
                                                                               : "mesh_weights")
                          << ',' << stage_names[part] << ',' << variant_names[v] << ',' << sample
                          << ',' << repetitions << ',' << ms << ',' << error[v] << ',' << candidates
                          << '\n';
            }
        std::cout.flush();
    }
}

int main(int argc, char** argv)
{
    const std::size_t threads = argc > 1 ? std::stoul(argv[1]) : 4;
    const std::string layout  = argc > 2 ? argv[2] : "real";
    const int         trial   = argc > 3 ? std::stoi(argv[3]) : 0;
    if (layout != "real" && layout != "complex")
        throw std::invalid_argument("transform must be real or complex");
    const auto transform = layout == "real" ? FftTransform::real : FftTransform::complex;
    std::array<std::size_t, 3> counts{512, 1024, 2048};
    std::array methods{MeshDifferentiation::spectral, MeshDifferentiation::mesh_weights};
    if (trial % 2)
    {
        std::reverse(counts.begin(), counts.end());
        std::reverse(methods.begin(), methods.end());
    }
    std::cout << std::setprecision(12)
              << "trial,sources,threads,transform,differentiation,stage,variant,sample,repetitions,"
                 "milliseconds,max_scaled_error,candidate_images\n";
    for (auto count : counts)
        for (auto method : methods) benchmark(count, threads, transform, method, trial);
}
