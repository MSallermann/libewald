/** @file benchmark_backends.cu
 * @brief Compare the prepared direct and particle-mesh paths on CPU and CUDA.
 */
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <libewald/backends/cufft.hpp>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/execution/cuda.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <random>
#include <string>
#include <vector>

namespace
{
using Clock                     = std::chrono::steady_clock;
constexpr std::size_t particles = 1024;
constexpr std::size_t mesh_size = 64;
constexpr double      alpha = 0.7, real_cutoff = 5.0, reciprocal_cutoff = 5.0, skin = 0.5;
const double          cell_length = 6.0 * std::cbrt(double(particles) / 32.0);
using Kernel                      = libewald::CartesianMultipoleKernel<1, 1>;
using Field                       = libewald::TensorField<double, 3>;

struct Timing
{
    double median;
    double minimum;
};

template <class Executor, class Callback>
Timing measure(const Executor& executor, Callback&& callback, std::size_t repeats = 7)
{
    std::vector<double> samples;
    samples.reserve(repeats);
    for (std::size_t i = 0; i < repeats; ++i)
    {
        const auto start = Clock::now();
        callback();
        executor.synchronize();
        samples.push_back(std::chrono::duration<double>(Clock::now() - start).count());
    }
    std::sort(samples.begin(), samples.end());
    return {samples[samples.size() / 2], samples.front()};
}

void make_system(Field& positions, Field& dipoles)
{
    std::mt19937_64                        generator(2026);
    std::uniform_real_distribution<double> uniform(0.0, cell_length);
    std::normal_distribution<double>       normal;
    for (std::size_t i = 0; i < particles; ++i)
    {
        for (std::size_t a = 0; a < 3; ++a) positions(i, a) = uniform(generator);
        for (std::size_t a = 0; a < 3; ++a) dipoles(i, a) = normal(generator);
    }
}

libewald::PeriodicCell<> benchmark_cell()
{
    libewald::Tensor<double, 3, 3> lattice;
    for (std::size_t a = 0; a < 3; ++a) lattice(a, a) = cell_length;
    return libewald::PeriodicCell<>(lattice);
}

template <class Executor>
Timing run_cpu(const std::string&              method,
               const libewald::PeriodicCell<>& cell,
               const Field&                    positions,
               const Field&                    dipoles,
               const Executor&                 executor)
{
    using Interpolation = libewald::DynamicBSplineInterpolation<>;
    using FieldKernel   = libewald::FieldKernel<double, Executor, Interpolation>;
    const std::vector<FieldKernel> kernels{FieldKernel(Kernel(alpha))};
    auto                           neighbors = libewald::VerletNeighborList<double, Executor>{};
    neighbors.rebuild(cell, positions, real_cutoff, skin, executor);
    Field                                result(positions.size());
    const Kernel::zero_mode_context_type context{};
    const std::array outputs{libewald::FieldOutput<double>{result.view(), context}};
    if (method == "direct")
    {
        libewald::PreparedPlan plan(
            cell, libewald::EwaldCutoffs<>{real_cutoff, reciprocal_cutoff}, kernels, executor);
        auto workspace = plan.make_workspace(executor);
        return measure(executor,
                       [&]
                       {
                           plan.evaluate_into(positions.view(),
                                              dipoles.view(),
                                              outputs,
                                              workspace,
                                              libewald::EvaluationNeighbors{neighbors.view()},
                                              executor);
                       });
    }
    libewald::PreparedPlan plan(
        cell,
        libewald::ParticleMeshParameters<>{{mesh_size, mesh_size, mesh_size},
                                           {real_cutoff, reciprocal_cutoff}},
        kernels,
        libewald::FftwBackend<>{executor.concurrency()},
        Interpolation{6},
        executor);
    auto workspace = plan.make_workspace(executor);
    return measure(executor,
                   [&]
                   {
                       plan.evaluate_into(positions.view(),
                                          dipoles.view(),
                                          outputs,
                                          workspace,
                                          libewald::EvaluationNeighbors{neighbors.view()},
                                          executor);
                   });
}

Timing run_cuda(const std::string&              method,
                const libewald::PeriodicCell<>& cell,
                const Field&                    host_positions,
                const Field&                    host_dipoles)
{
    using namespace libewald;
    using Interpolation = DynamicBSplineInterpolation<>;
    using FieldKernel   = libewald::FieldKernel<double, CudaExecutor, Interpolation>;
    const CudaExecutor executor(0);
    CudaBuffer<double> positions_storage(host_positions.size() * 3, executor);
    CudaBuffer<double> dipoles_storage(host_dipoles.size() * 3, executor);
    CudaBuffer<double> result_storage(host_positions.size() * 3, executor);
    positions_storage.upload_async({host_positions.data(), host_positions.size() * 3}, executor);
    dipoles_storage.upload_async({host_dipoles.data(), host_dipoles.size() * 3}, executor);
    TensorFieldView<const double, 3> positions(positions_storage.data(), particles);
    TensorFieldView<const double, 3> dipoles(dipoles_storage.data(), particles);
    TensorFieldView<double, 3>       result(result_storage.data(), particles);
    const std::vector<FieldKernel>   kernels{FieldKernel(Kernel(alpha))};
    auto                             neighbors = VerletNeighborList<double, CudaExecutor>{};
    neighbors.rebuild(cell, positions, real_cutoff, skin, executor);
    const Kernel::zero_mode_context_type context{};
    const std::array                     outputs{FieldOutput<double>{result, context}};
    if (method == "direct")
    {
        PreparedPlan plan(cell, EwaldCutoffs<>{real_cutoff, reciprocal_cutoff}, kernels, executor);
        auto         workspace = plan.make_workspace(executor);
        return measure(executor,
                       [&]
                       {
                           plan.evaluate_into(FieldView<const double>(positions),
                                              FieldView<const double>(dipoles),
                                              outputs,
                                              workspace,
                                              EvaluationNeighbors{neighbors.view()},
                                              executor);
                       });
    }
    PreparedPlan plan(cell,
                      ParticleMeshParameters<>{{mesh_size, mesh_size, mesh_size},
                                               {real_cutoff, reciprocal_cutoff}},
                      kernels,
                      CufftBackend<>{},
                      Interpolation{6},
                      executor);
    auto         workspace = plan.make_workspace(executor);
    return measure(executor,
                   [&]
                   {
                       plan.evaluate_into(FieldView<const double>(positions),
                                          FieldView<const double>(dipoles),
                                          outputs,
                                          workspace,
                                          EvaluationNeighbors{neighbors.view()},
                                          executor);
                   });
}
}  // namespace

int main()
{
    Field positions(particles), dipoles(particles);
    make_system(positions, dipoles);
    const auto    cell = benchmark_cell();
    std::ofstream csv("benchmark/results/backends.csv");
    csv << "method,backend,threads,median_seconds,minimum_seconds\n";
    for (std::size_t threads = 1; threads <= 4; ++threads)
    {
        const libewald::OpenMPExecutor executor(threads);
        for (const char* method : {"direct", "particle_mesh"})
        {
            const auto timing = run_cpu(method, cell, positions, dipoles, executor);
            std::cout << method << " openmp threads=" << threads
                      << " median=" << timing.median * 1000.0 << " ms\n";
            csv << method << ",openmp," << threads << ',' << std::setprecision(17) << timing.median
                << ',' << timing.minimum << '\n';
        }
    }
    for (const char* method : {"direct", "particle_mesh"})
    {
        const auto timing = run_cuda(method, cell, positions, dipoles);
        std::cout << method << " cuda median=" << timing.median * 1000.0 << " ms\n";
        csv << method << ",cuda,1," << std::setprecision(17) << timing.median << ','
            << timing.minimum << '\n';
    }
}
