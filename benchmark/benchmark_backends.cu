/** @file benchmark_backends.cu
 * @brief Prepared dipole-field evaluation on OpenMP (1--4 threads) and CUDA.
 * Setup, neighbor rebuilding and transfers are excluded. Each timed evaluation
 * includes executor synchronization so GPU timings measure completed work.
 */

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <libewald/backends/cufft.hpp>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/particle_mesh.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <numeric>
#include <random>

#ifndef _OPENMP
#error "The backend benchmark requires OpenMP in the CUDA host compilation"
#endif
#include <string>
#include <string_view>
#include <vector>

// Match execution.hpp: declare stable runtime entry points without a vendor omp.h.
extern "C" int  omp_get_num_threads();
extern "C" void omp_set_dynamic(int);

namespace
{
using Kernel                      = libewald::CartesianMultipoleKernel<1, 0>;
using Field                       = libewald::TensorField<double, 3>;
using ConstView                   = libewald::TensorFieldView<const double, 3>;
using View                        = libewald::TensorFieldView<double, 3>;
constexpr std::size_t   particles = 1024;
constexpr std::uint64_t seed      = 2026;
constexpr double        alpha = 0.7, real_cutoff = 5.0, reciprocal_cutoff = 5.0, skin = 0.5;
constexpr std::size_t   mesh_size = 64, spline_order = 6;
// Preserve the earlier benchmark density: 32 particles in a box of side 6.
const double cell_length = 6.0 * std::cbrt(double(particles) / 32.0);

struct Options
{
    bool                  gpu_stages = false;
    std::size_t           repeats = 9, warmups = 2;
    std::filesystem::path output = "benchmark/results/backends.csv";
};

Options parse_options(int argc, char** argv)
{
    Options options;
    bool    output_set = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view option(argv[i]);
        if (option == "--help")
        {
            std::cout << "Usage: benchmark_backends [--gpu-stages] [--repeats N] [--warmups N] "
                         "[--output PATH]\n"
                         "1024 dipoles, double precision, OpenMP 1--4 threads and CUDA device 0.\n"
                         "Direct Ewald and PME: alpha=0.7, real cutoff=5, reciprocal cutoff=5.\n"
                         "PME: 64^3 grid, B-spline order 6. Default: 9 repeats, 2 warmups.\n"
                         "--gpu-stages: profile CUDA PME stages only; output defaults to "
                         "benchmark/results/gpu_stages.csv.\n"
                         "Times include completion; exclude preparation, neighbor rebuilds and "
                         "transfers.\n";
            std::exit(0);
        }
        if (option == "--gpu-stages")
        {
            options.gpu_stages = true;
            continue;
        }
        if (option != "--repeats" && option != "--warmups" && option != "--output")
            throw std::invalid_argument("Unknown option: " + std::string(option));
        if (++i == argc) throw std::invalid_argument("Missing value for " + std::string(option));
        if (option == "--output")
        {
            options.output = argv[i];
            output_set     = true;
        }
        else
        {
            const std::string_view value(argv[i]);
            std::size_t            count{};
            const auto [end, error] =
                std::from_chars(value.data(), value.data() + value.size(), count);
            if (error != std::errc{} || end != value.data() + value.size() || count == 0)
                throw std::invalid_argument("Counts must be positive integers");
            (option == "--repeats" ? options.repeats : options.warmups) = count;
        }
    }
    if (options.gpu_stages && !output_set) options.output = "benchmark/results/gpu_stages.csv";
    return options;
}

void make_system(Field& positions, Field& dipoles)
{
    std::mt19937_64                        generator(seed);
    std::uniform_real_distribution<double> uniform(0, cell_length);
    std::normal_distribution<double>       normal;
    for (std::size_t i = 0; i < particles; ++i)
    {
        bool placed = false;
        for (std::size_t attempt = 0; attempt < 10000 && !placed; ++attempt)
        {
            for (std::size_t a = 0; a < 3; ++a) positions(i, a) = uniform(generator);
            placed = true;
            for (std::size_t j = 0; j < i; ++j)
            {
                double squared = 0;
                for (std::size_t a = 0; a < 3; ++a)
                {
                    double d = positions(i, a) - positions(j, a);
                    d -= cell_length * std::round(d / cell_length);
                    squared += d * d;
                }
                if (squared < 0.4 * 0.4)
                {
                    placed = false;
                    break;
                }
            }
        }
        if (!placed) throw std::runtime_error("Could not generate separated particles");
        double norm = 0;
        for (std::size_t a = 0; a < 3; ++a)
        {
            dipoles(i, a) = normal(generator);
            norm += dipoles(i, a) * dipoles(i, a);
        }
        for (std::size_t a = 0; a < 3; ++a) dipoles(i, a) /= std::sqrt(norm);
    }
}

struct Timing
{
    double median, minimum;
};

template <class Executor, class Evaluate>
Timing measure(const Options& options, const Executor& executor, Evaluate evaluate)
{
    for (std::size_t i = 0; i < options.warmups; ++i) evaluate();
    executor.synchronize();
    std::vector<double> samples(options.repeats);
    for (auto& sample : samples)
    {
        const auto start = std::chrono::steady_clock::now();
        evaluate();
        // Identical wall-clock boundary on both backends; never time just a launch.
        executor.synchronize();
        sample = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    const auto middle = samples.size() / 2;
    return {(samples[middle] + samples[(samples.size() - 1) / 2]) / 2, samples.front()};
}

struct Row
{
    std::string method, backend;
    std::size_t threads;
    Timing      timing;
    double      relative_l2, maximum_error;
};

// Accuracy checks are deliberately outside the measured region. A common direct
// reference separates PME interpolation error from CPU/GPU arithmetic differences.
Row make_row(std::string method,
             std::string backend,
             std::size_t threads,
             Timing      timing,
             ConstView   field,
             ConstView   reference)
{
    double squared_error = 0, squared_reference = 0, maximum = 0;
    for (std::size_t i = 0; i < particles; ++i)
        for (std::size_t a = 0; a < 3; ++a)
        {
            if (!std::isfinite(field(i, a))) throw std::runtime_error("Nonfinite field");
            const double error = field(i, a) - reference(i, a);
            squared_error += error * error;
            squared_reference += reference(i, a) * reference(i, a);
            maximum = std::max(maximum, std::abs(error));
        }
    const double relative = std::sqrt(squared_error / squared_reference);
    if (relative > (method == "direct" ? 1.e-10 : 1.e-3))
        throw std::runtime_error("Field disagreement exceeds benchmark tolerance");
    std::cout << std::left << std::setw(15) << method << std::setw(8) << backend
              << " threads=" << threads << "  median=" << timing.median * 1000
              << " ms  min=" << timing.minimum * 1000 << " ms  relative L2=" << relative
              << std::endl;
    return {std::move(method), std::move(backend), threads, timing, relative, maximum};
}

template <class Executor, class Backend, class Collect>
void run_backend(const Options&                  options,
                 const libewald::PeriodicCell<>& cell,
                 const Executor&                 executor,
                 const Backend&                  backend,
                 ConstView                       positions,
                 ConstView                       sources,
                 View                            output,
                 Collect                         collect)
{
    const Kernel                   kernel(alpha);
    Kernel::zero_mode_context_type context;
    context.volume = cell.volume();  // Conducting boundary; no surface field.
    libewald::VerletNeighborList<double, Executor> neighbors;
    neighbors.rebuild(cell, positions, real_cutoff, skin, executor);
    {
        libewald::EwaldPlan plan(cell,
                                 kernel,
                                 libewald::EwaldCutoffs<>{.real_space       = real_cutoff,
                                                          .reciprocal_space = reciprocal_cutoff},
                                 executor);
        libewald::EwaldWorkspace<Kernel, Executor> workspace(plan.reciprocal_vectors().size(),
                                                             executor);
        auto                                       timing = measure(options,
                                                                    executor,
                                                                    [&]
                                                                    {
                                  libewald::evaluate_into(plan,
                                                          positions,
                                                          sources,
                                                          output,
                                                          context,
                                                          workspace,
                                                          neighbors.view(),
                                                          executor);
                                                                    });
        collect("direct", timing);
    }
    {
        libewald::ParticleMeshPlan plan(
            cell,
            kernel,
            libewald::ParticleMeshParameters<>{.grid = {mesh_size, mesh_size, mesh_size},
                                               .reciprocal_space_cutoff = reciprocal_cutoff,
                                               .real_space_cutoff       = real_cutoff},
            backend,
            libewald::BSplineMeshInterpolation<spline_order>{},
            executor);
        libewald::ParticleMeshWorkspace workspace(plan, executor);
        auto                            timing = measure(options,
                                                         executor,
                                                         [&]
                                                         {
                                  libewald::evaluate_into(plan,
                                                          positions,
                                                          sources,
                                                          output,
                                                          context,
                                                          workspace,
                                                          neighbors.view(),
                                                          executor);
                                                         });
        collect("particle_mesh", timing);
    }
}

// Events bracket work on the executor's stream. Synchronize only after the last
// stage, so the profile retains the normal asynchronous launch sequence.
struct CudaEvent
{
    cudaEvent_t value{};
    CudaEvent() { libewald::detail::check_cuda(cudaEventCreate(&value)); }
    ~CudaEvent() { cudaEventDestroy(value); }
    CudaEvent(const CudaEvent&)            = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
};

void run_gpu_stages(const Options&                  options,
                    const libewald::PeriodicCell<>& cell,
                    const libewald::CudaExecutor&   executor,
                    ConstView                       positions,
                    ConstView                       sources,
                    libewald::CudaBuffer<double>&   output,
                    std::string                     device)
{
    using namespace libewald;
    using Interpolation = BSplineMeshInterpolation<spline_order>;
    const Kernel                   kernel(alpha);
    Kernel::zero_mode_context_type context;
    context.volume = cell.volume();
    VerletNeighborList<double, CudaExecutor> neighbors;
    neighbors.rebuild(cell, positions, real_cutoff, skin, executor);
    ParticleMeshPlan plan(
        cell,
        kernel,
        ParticleMeshParameters<>{{mesh_size, mesh_size, mesh_size}, reciprocal_cutoff, real_cutoff},
        CufftBackend<>{},
        Interpolation{},
        executor);
    ParticleMeshWorkspace workspace(plan, executor);
    const View            result(output.data(), particles);
    const auto            full_evaluation = [&]
    {
        evaluate_into(
            plan, positions, sources, result, context, workspace, neighbors.view(), executor);
    };
    const auto             wall = measure(options, executor, full_evaluation);
    CudaHostBuffer<double> reference(3 * particles), profiled(3 * particles);
    output.download_async({reference.data(), reference.size()}, executor);
    executor.synchronize();

    constexpr std::array                    names{"clear_mesh",
                                                  "spread_particles",
                                                  "forward_fft",
                                                  "reciprocal_modes",
                                                  "inverse_fft",
                                                  "gather_particles",
                                                  "real_space",
                                                  "self_and_zero"};
    std::array<CudaEvent, names.size() + 1> events;
    // Last sample series is elapsed time across the entire instrumented stream.
    std::array<std::vector<double>, names.size() + 1> samples;
    for (auto& series : samples) series.reserve(options.repeats);
    auto&      input    = workspace.source_grid();
    auto&      grid     = workspace.result_grid();
    const auto channels = detail::mode_channels(plan);
    for (std::size_t iteration = 0; iteration < options.warmups + options.repeats; ++iteration)
    {
        std::size_t boundary = 0;
        auto        mark     = [&]
        { detail::check_cuda(cudaEventRecord(events[boundary++].value, executor.stream())); };
        mark();
        // These are the same tasks and ordering as mesh_reciprocal followed by
        // evaluate_into's real-space and correction stages. Keep profiling out
        // of the library API; verify the resulting field against evaluate_into.
        executor.for_each(input.size(), detail::ClearMesh<decltype(input.view())>{input.view()});
        mark();
        using Scatter = detail::ScatterParticles<Interpolation, ConstView, ConstView, CudaExecutor>;
        executor.for_each(
            particles,
            detail::ScatterMesh<Scatter, decltype(input.view()), detail::AtomicAddMeshValue>{
                {plan.interpolation(),
                 cell,
                 plan.parameters().grid,
                 plan.point_count(),
                 positions,
                 sources},
                input.view(),
                {}});
        mark();
        plan.forward_plan().execute(input, workspace.fft_scratch(), executor);
        mark();
        executor.for_each(plan.point_count(),
                          detail::ApplyMeshModes<Kernel::source_type,
                                                 decltype(channels),
                                                 decltype(input.view()),
                                                 decltype(grid.view())>{plan.point_count(),
                                                                        plan.correction_data(),
                                                                        1 / cell.volume(),
                                                                        channels,
                                                                        input.view(),
                                                                        grid.view()});
        mark();
        plan.backward_plan().execute(grid, workspace.fft_scratch(), executor);
        mark();
        executor.for_each(particles,
                          detail::GatherParticles<Interpolation,
                                                  ConstView,
                                                  View,
                                                  decltype(grid.view()),
                                                  CudaExecutor>{plan.interpolation(),
                                                                cell,
                                                                plan.parameters().grid,
                                                                plan.point_count(),
                                                                positions,
                                                                result,
                                                                grid.view()});
        mark();
        detail::accumulate_real_space(cell,
                                      kernel,
                                      real_cutoff,
                                      plan.real_space_translations(),
                                      positions,
                                      sources,
                                      neighbors.view(),
                                      result,
                                      executor);
        mark();
        detail::accumulate_self_and_zero(kernel, sources, result, context, executor);
        mark();
        detail::check_cuda(cudaEventSynchronize(events.back().value));
        if (iteration < options.warmups) continue;
        for (std::size_t stage = 0; stage <= names.size(); ++stage)
        {
            float      milliseconds = 0;
            const auto first        = stage == names.size() ? 0 : stage;
            const auto last         = stage == names.size() ? names.size() : stage + 1;
            detail::check_cuda(
                cudaEventElapsedTime(&milliseconds, events[first].value, events[last].value));
            samples[stage].push_back(milliseconds / 1000.0);
        }
    }
    output.download_async({profiled.data(), profiled.size()}, executor);
    executor.synchronize();
    double squared_error = 0, squared_reference = 0;
    for (std::size_t i = 0; i < reference.size(); ++i)
    {
        if (!std::isfinite(profiled.data()[i]))
            throw std::runtime_error("Nonfinite profiled field");
        const double difference = profiled.data()[i] - reference.data()[i];
        squared_error += difference * difference;
        squared_reference += reference.data()[i] * reference.data()[i];
    }
    const double relative = std::sqrt(squared_error / squared_reference);
    if (!std::isfinite(relative) || relative > 1.e-11)
        throw std::runtime_error("Profiled stages disagree with normal PME evaluation");
    const double mean_total =
        std::accumulate(samples.back().begin(), samples.back().end(), 0.0) / options.repeats;
    if (!options.output.parent_path().empty())
        std::filesystem::create_directories(options.output.parent_path());
    std::ofstream csv(options.output);
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    for (std::size_t i = 0; (i = device.find('"', i)) != std::string::npos; i += 2)
        device.insert(i, 1, '"');
    csv << "stage,mean_seconds,median_seconds,minimum_seconds,fraction_of_mean_total,"
           "uninstrumented_wall_median_seconds,uninstrumented_wall_minimum_seconds,"
           "relative_l2_vs_uninstrumented,particles,precision,kernel,cell_length,alpha,"
           "real_cutoff,reciprocal_cutoff,neighbor_skin,mesh_size,spline_order,repeats,warmups,"
           "seed,cuda_device\n"
        << std::setprecision(17);
    std::cout << "CUDA stream-event timings (no synchronization between stages):\n";
    for (std::size_t stage = 0; stage <= names.size(); ++stage)
    {
        auto&        series = samples[stage];
        const double mean   = std::accumulate(series.begin(), series.end(), 0.0) / series.size();
        std::sort(series.begin(), series.end());
        const double median = (series[series.size() / 2] + series[(series.size() - 1) / 2]) / 2;
        const auto   name   = stage == names.size() ? "total_gpu" : names[stage];
        std::cout << std::left << std::setw(20) << name << " median=" << median * 1000
                  << " ms  mean=" << mean * 1000 << " ms  share=" << 100 * mean / mean_total
                  << "%\n";
        csv << name << ',' << mean << ',' << median << ',' << series.front() << ','
            << mean / mean_total << ',' << wall.median << ',' << wall.minimum << ',' << relative
            << ',' << particles << ",double,dipole_field," << cell_length << ',' << alpha << ','
            << real_cutoff << ',' << reciprocal_cutoff << ',' << skin << ',' << mesh_size << ','
            << spline_order << ',' << options.repeats << ',' << options.warmups << ',' << seed
            << ",\"" << device << "\"\n";
    }
    std::cout << "Uninstrumented PME wall time: median=" << wall.median * 1000
              << " ms, minimum=" << wall.minimum * 1000 << " ms\n"
              << "Relative L2 difference from normal PME: " << relative << '\n'
              << "CSV: " << options.output << '\n';
}

void write_csv(const Options& options, const std::vector<Row>& rows, std::string device)
{
    if (!options.output.parent_path().empty())
        std::filesystem::create_directories(options.output.parent_path());
    std::ofstream csv(options.output);
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    // Quote the device string for CSV, including any embedded quotation marks.
    for (std::size_t i = 0; (i = device.find('"', i)) != std::string::npos; i += 2)
        device.insert(i, 1, '"');
    csv << "method,backend,threads,fft_threads,particles,precision,kernel,median_seconds,minimum_"
           "seconds,"
           "speedup_vs_omp1_same_method,relative_l2_vs_direct,max_abs_vs_direct,cell_length,alpha,"
           "real_cutoff,reciprocal_cutoff,neighbor_skin,mesh_size,spline_order,repeats,warmups,"
           "seed,cuda_device\n";
    csv << std::setprecision(17);
    for (const auto& row : rows)
    {
        const auto baseline = std::find_if(rows.begin(),
                                           rows.end(),
                                           [&](const Row& value)
                                           {
                                               return value.backend == "openmp" &&
                                                      value.threads == 1 &&
                                                      value.method == row.method;
                                           });
        csv << row.method << ',' << row.backend << ',' << row.threads << ','
            << (row.method == "particle_mesh" && row.backend == "openmp" ? row.threads : 0) << ','
            << particles << ",double,dipole_field," << row.timing.median << ','
            << row.timing.minimum << ',' << baseline->timing.median / row.timing.median << ','
            << row.relative_l2 << ',' << row.maximum_error << ',' << cell_length << ',' << alpha
            << ',' << real_cutoff << ',' << reciprocal_cutoff << ',' << skin << ',';
        if (row.method == "particle_mesh")
            csv << mesh_size << ',' << spline_order;
        else
            csv << ',';
        csv << ',' << options.repeats << ',' << options.warmups << ',' << seed << ",\"" << device
            << "\"\n";
    }
}
}  // namespace

int main(int argc, char** argv)
{
    try
    {
        const auto options = parse_options(argc, argv);
        omp_set_dynamic(0);
        cudaDeviceProp device{};
        libewald::detail::check_cuda(cudaGetDeviceProperties(&device, 0));
        std::cout << "1024 unit dipoles, double precision; cell length=" << cell_length
                  << "; alpha=" << alpha << "; cutoffs=" << real_cutoff << ", " << reciprocal_cutoff
                  << "; PME=" << mesh_size << "^3, spline order " << spline_order
                  << "; CUDA=" << device.name << '\n';
        libewald::Tensor<double, 3, 3> lattice;
        for (std::size_t a = 0; a < 3; ++a) lattice(a, a) = cell_length;
        const libewald::PeriodicCell cell(lattice);
        Field positions(particles), sources(particles), output(particles), reference(particles);
        make_system(positions, sources);
        std::vector<Row> rows;
        for (std::size_t threads = 1; !options.gpu_stages && threads <= 4; ++threads)
        {
            const libewald::OpenMPExecutor executor(threads);
            std::vector<int>               team_sizes(threads);
            executor.for_each(threads,
                              [&](std::size_t i) { team_sizes[i] = omp_get_num_threads(); });
            if (!std::all_of(team_sizes.begin(),
                             team_sizes.end(),
                             [&](int count) { return count == static_cast<int>(threads); }))
                throw std::runtime_error(
                    "OpenMP runtime did not provide the requested thread count");
            run_backend(
                options,
                cell,
                executor,
                libewald::FftwBackend<>(threads),
                positions.view(),
                sources.view(),
                output.view(),
                [&](std::string method, Timing timing)
                {
                    if (threads == 1 && method == "direct") reference = output;
                    rows.push_back(make_row(
                        method, "openmp", threads, timing, output.view(), reference.view()));
                });
        }
        const libewald::CudaExecutor     executor(0);
        constexpr auto                   scalars = 3 * particles;
        libewald::CudaHostBuffer<double> hp(scalars), hs(scalars), hy(scalars);
        std::copy_n(positions.data(), scalars, hp.data());
        std::copy_n(sources.data(), scalars, hs.data());
        libewald::CudaBuffer<double> dp(scalars, executor), ds(scalars, executor),
            dy(scalars, executor);
        dp.upload_async({hp.data(), scalars}, executor);
        ds.upload_async({hs.data(), scalars}, executor);
        executor.synchronize();
        if (options.gpu_stages)
        {
            run_gpu_stages(options,
                           cell,
                           executor,
                           ConstView(dp.data(), particles),
                           ConstView(ds.data(), particles),
                           dy,
                           device.name);
            return 0;
        }
        run_backend(
            options,
            cell,
            executor,
            libewald::CufftBackend<>{},
            ConstView(dp.data(), particles),
            ConstView(ds.data(), particles),
            View(dy.data(), particles),
            [&](std::string method, Timing timing)
            {
                dy.download_async({hy.data(), scalars}, executor);
                executor.synchronize();
                rows.push_back(make_row(
                    method, "cuda", 0, timing, ConstView(hy.data(), particles), reference.view()));
            });
        write_csv(options, rows, device.name);
        std::cout << "CSV: " << options.output << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
