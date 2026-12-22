// Isolate mesh-to-particle interpolation, including stencil preparation.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <libewald/ewald/mesh/simd/interpolation.hpp>
#include <libewald/execution/host.hpp>
#include <random>
using namespace libewald;
using Clock = std::chrono::steady_clock;
volatile double checksum;

template <class F>
double seconds(F&& f, std::size_t repetitions)
{
    const auto start = Clock::now();
    for (std::size_t i = 0; i < repetitions; ++i)
    {
        f();
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    return std::chrono::duration<double>(Clock::now() - start).count();
}

template <class R, std::size_t Order, std::size_t Components>
void measure(std::size_t n, int threads)
{
    Tensor<R, 3, 3> lattice;
    lattice(0, 0) = lattice(1, 1) = lattice(2, 2) = R(8);
    lattice(0, 1)                                 = R(.7);
    const PeriodicCell<R>             cell(lattice);
    const GridShape                   shape{32, 32, 32};
    TensorField<R, 3>                 positions(n);
    TensorField<R, Components>        scalar(n), stencil(n), particles(n);
    std::vector<R>                    storage(2 * Components * shape.point_count());
    ComplexView<R>                    mesh(storage.data(), storage.size() / 2);
    std::mt19937                      gen(37);
    std::uniform_real_distribution<R> u(R(-1), R(1));
    for (auto& v : storage) v = u(gen);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t a = 0; a < 3; ++a) positions(i, a) = R(8) * u(gen);
    const BSplineMeshInterpolation<Order, R>                              ordinary;
    const SimdBSplineMeshInterpolation<Order, R, MeshSimdAxis::stencil>   along_stencil;
    const SimdBSplineMeshInterpolation<Order, R, MeshSimdAxis::particles> along_particles;
    const OpenMPExecutor                                                  executor(threads);
    auto                                                                  run = [&](int variant)
    {
        if (variant == 0)
            libewald::mesh::submit_mesh_gather(
                ordinary, cell, shape, positions, mesh, scalar, executor);
        if (variant == 1)
            libewald::mesh::submit_mesh_gather(
                along_stencil, cell, shape, positions, mesh, stencil, executor);
        if (variant == 2)
            libewald::mesh::submit_mesh_gather(
                along_particles, cell, shape, positions, mesh, particles, executor);
    };
    for (int v = 0; v < 3; ++v) run(v);
    double error[3]{};
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t c = 0; c < Components; ++c)
        {
            error[1] = std::max(error[1], std::abs(double(stencil(i, c) - scalar(i, c))));
            error[2] = std::max(error[2], std::abs(double(particles(i, c) - scalar(i, c))));
        }
    if (std::max(error[1], error[2]) > (sizeof(R) == 4 ? 2e-6 : 2e-14))
        throw std::runtime_error("Interpolation accuracy failed");
    std::array<std::size_t, 3> repetitions;
    for (int v = 0; v < 3; ++v)
    {
        repetitions[v] = 1;
        while (seconds([&] { run(v); }, repetitions[v]) < .005) repetitions[v] *= 2;
    }
    std::array<std::array<double, 5>, 3> timings;
    for (int sample = 0; sample < 5; ++sample)
        for (int j = 0; j < 3; ++j)
        {
            const int v        = (j + sample) % 3;
            timings[v][sample] = seconds([&] { run(v); }, repetitions[v]) / repetitions[v];
        }
    double sum = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t c = 0; c < Components; ++c)
            sum += scalar(i, c) + stencil(i, c) + particles(i, c);
    checksum = sum;
    const char* names[]{"scalar", "stencil", "particles"};
    for (int v = 0; v < 3; ++v)
    {
        std::sort(timings[v].begin(), timings[v].end());
        std::cout << (sizeof(R) == 4 ? "float" : "double") << ',' << Order << ',' << Components
                  << ',' << n << ',' << threads << ',' << names[v] << ',' << timings[v][2] * 1e3
                  << ',' << error[v] << '\n';
    }
}
template <class R>
void precision(std::size_t n, int threads)
{
    measure<R, 4, 1>(n, threads);
    measure<R, 4, 10>(n, threads);
    measure<R, 6, 1>(n, threads);
    measure<R, 6, 10>(n, threads);
}
int main(int argc, char** argv)
{
    std::cout << std::setprecision(10)
              << "precision,order,components,sources,threads,variant,milliseconds,max_abs_error\n";
    const int threads = argc > 1 ? std::stoi(argv[1]) : 1;
    for (std::size_t n : {256, 1024, 4096, 16384})
    {
        precision<float>(n, threads);
        precision<double>(n, threads);
    }
}
