/** @file benchmark_multipole_representations.cu
 * @brief Compare Cartesian, packed-symmetric, and tesseral multipole kernels.
 *
 * The three kernels receive mathematically equivalent moments. Timings cover
 * repeated complete direct or particle-mesh Ewald evaluations after preparation
 * and transfers.
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <libewald/backends/cufft.hpp>
#include <libewald/backends/fftw.hpp>
#include <libewald/core.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/execution/cuda.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#ifndef LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER
#define LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER 4
#endif

namespace
{
enum class Representation
{
    cartesian,
    symmetric,
    tesseral,
};

constexpr std::string_view representation_name(Representation representation)
{
    switch (representation)
    {
        case Representation::cartesian:
            return "cartesian";
        case Representation::symmetric:
            return "symmetric";
        case Representation::tesseral:
            return "tesseral";
    }
    return "unknown";
}

enum class Method
{
    direct,
    particle_mesh,
};

constexpr std::string_view method_name(Method method)
{
    return method == Method::direct ? "direct" : "particle_mesh";
}

struct Options
{
    std::size_t           particles   = 1024;
    std::size_t           cpu_threads = 4;
    std::size_t           repeats     = 7;
    std::size_t           warmups     = 2;
    std::size_t           mesh_size   = 32;
    std::filesystem::path output      = "benchmark/results/multipole_representations.csv";
};

std::size_t positive_count(std::string_view text, std::string_view option)
{
    std::size_t value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value == 0)
        throw std::invalid_argument(std::string(option) + " requires a positive integer");
    return value;
}

Options parse_options(int argc, char** argv)
{
    Options options;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view option(argv[i]);
        if (option == "--help")
        {
            std::cout
                << "Usage: benchmark_multipole_representations [options]\n"
                   "Compare direct and particle-mesh multipole representations at ranks 0--4.\n"
                   "Options: --particles N --cpu-threads N --repeats N --warmups N\n"
                   "         --mesh-size N --output PATH\n"
                   "The CPU runs use 1..N OpenMP threads; every case also runs on CUDA.\n";
            std::exit(0);
        }
        if (option != "--particles" && option != "--cpu-threads" && option != "--repeats" &&
            option != "--warmups" && option != "--mesh-size" && option != "--output")
            throw std::invalid_argument("Unknown option: " + std::string(option));
        if (++i == argc) throw std::invalid_argument("Missing value for " + std::string(option));
        if (option == "--output")
            options.output = argv[i];
        else if (option == "--particles")
            options.particles = positive_count(argv[i], option);
        else if (option == "--cpu-threads")
            options.cpu_threads = positive_count(argv[i], option);
        else if (option == "--repeats")
            options.repeats = positive_count(argv[i], option);
        else if (option == "--mesh-size")
            options.mesh_size = positive_count(argv[i], option);
        else
            options.warmups = positive_count(argv[i], option);
    }
    return options;
}

constexpr double        alpha             = 0.7;
constexpr double        real_space_cutoff = 5.0;
constexpr double        reciprocal_cutoff = 5.0;
constexpr double        neighbor_skin     = 0.5;
constexpr std::size_t   spline_order      = 4;
constexpr std::uint64_t seed              = 2026;

using PositionField = libewald::TensorField<double, 3>;
using ResultField   = libewald::TensorField<double, 3>;

template <std::size_t Rank>
struct MultipoleData
{
    using CartesianKernel = libewald::CartesianMultipoleKernel<Rank, 1>;
    using SymmetricKernel = libewald::SymmetricMultipoleKernel<Rank, 1>;
    using TesseralKernel  = libewald::TesseralMultipoleKernel<Rank, 1>;
    using CartesianField =
        libewald::detail::field_for_tensor_t<typename CartesianKernel::source_type>;
    using SymmetricField =
        libewald::detail::field_for_tensor_t<typename SymmetricKernel::source_type>;
    using TesseralField =
        libewald::detail::field_for_tensor_t<typename TesseralKernel::source_type>;

    explicit MultipoleData(std::size_t count)
        : positions(count),
          cartesian_sources(count),
          symmetric_sources(count),
          tesseral_sources(count)
    {
    }

    PositionField         positions;
    CartesianField        cartesian_sources;
    SymmetricField        symmetric_sources;
    TesseralField         tesseral_sources;
    std::array<double, 3> total_dipole{};
};

template <std::size_t Rank>
MultipoleData<Rank> make_data(std::size_t count, double cell_length)
{
    MultipoleData<Rank>                    data(count);
    std::mt19937_64                        generator(seed + Rank);
    std::uniform_real_distribution<double> position_distribution(0.0, cell_length);
    std::normal_distribution<double>       moment_distribution;

    for (std::size_t particle = 0; particle < count; ++particle)
    {
        bool placed = false;
        for (std::size_t attempt = 0; attempt != 10000 && !placed; ++attempt)
        {
            for (std::size_t axis = 0; axis < 3; ++axis)
                data.positions(particle, axis) = position_distribution(generator);
            placed = true;
            for (std::size_t previous = 0; previous < particle && placed; ++previous)
            {
                double squared_distance = 0.0;
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    double displacement =
                        data.positions(particle, axis) - data.positions(previous, axis);
                    displacement -= cell_length * std::round(displacement / cell_length);
                    squared_distance += displacement * displacement;
                }
                placed = squared_distance >= 0.4 * 0.4;
            }
        }
        if (!placed) throw std::runtime_error("Could not generate separated particles");

        auto   tesseral = data.tesseral_sources[particle];
        double norm     = 0.0;
        for (std::size_t component = 0; component < decltype(tesseral)::size; ++component)
        {
            tesseral.data()[component] = moment_distribution(generator);
            norm += tesseral.data()[component] * tesseral.data()[component];
        }
        const double scale = 1.0 / std::sqrt(norm);
        for (std::size_t component = 0; component < decltype(tesseral)::size; ++component)
            tesseral.data()[component] *= scale;

        const auto full   = libewald::multipole::expand_tesseral<Rank>(tesseral);
        const auto packed = libewald::multipole::pack_symmetric<Rank>(full);
        for (std::size_t component = 0; component < decltype(full)::size; ++component)
            data.cartesian_sources[particle].data()[component] = full.data()[component];
        for (std::size_t component = 0; component < decltype(packed)::size; ++component)
            data.symmetric_sources[particle].data()[component] = packed.data()[component];

        if constexpr (Rank == 0)
        {
            for (std::size_t axis = 0; axis < 3; ++axis)
                data.total_dipole[axis] += full.data()[0] * data.positions(particle, axis);
        }
        else if constexpr (Rank == 1)
        {
            for (std::size_t axis = 0; axis < 3; ++axis)
                data.total_dipole[axis] += full.data()[axis];
        }
    }
    return data;
}

template <std::size_t Rank, Representation Rep>
const auto& source_for(const MultipoleData<Rank>& data)
{
    if constexpr (Rep == Representation::cartesian)
        return data.cartesian_sources;
    else if constexpr (Rep == Representation::symmetric)
        return data.symmetric_sources;
    else
        return data.tesseral_sources;
}

template <std::size_t Rank, Representation Rep>
struct Traits;

template <std::size_t Rank>
struct Traits<Rank, Representation::cartesian>
{
    using Kernel = libewald::CartesianMultipoleKernel<Rank, 1>;
};

template <std::size_t Rank>
struct Traits<Rank, Representation::symmetric>
{
    using Kernel = libewald::SymmetricMultipoleKernel<Rank, 1>;
};

template <std::size_t Rank>
struct Traits<Rank, Representation::tesseral>
{
    using Kernel = libewald::TesseralMultipoleKernel<Rank, 1>;
};

struct Timing
{
    double median  = 0.0;
    double minimum = 0.0;
};

template <class Executor, class Evaluation>
Timing measure(const Options& options, const Executor& executor, Evaluation evaluation)
{
    for (std::size_t iteration = 0; iteration < options.warmups; ++iteration) evaluation();
    executor.synchronize();
    std::vector<double> samples(options.repeats);
    for (double& sample : samples)
    {
        const auto start = std::chrono::steady_clock::now();
        evaluation();
        executor.synchronize();
        sample = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    const std::size_t middle = samples.size() / 2;
    return {(samples[middle] + samples[(samples.size() - 1) / 2]) / 2.0, samples.front()};
}

struct Metrics
{
    double relative_l2 = 0.0;
    double maximum     = 0.0;
};

template <class Output>
Metrics compare(const Output& output, const ResultField& reference)
{
    double error_squared     = 0.0;
    double reference_squared = 0.0;
    double maximum           = 0.0;
    for (std::size_t particle = 0; particle < output.size(); ++particle)
        for (std::size_t component = 0; component < ResultField::tensor_size; ++component)
        {
            if (!std::isfinite(output(particle, component)))
                throw std::runtime_error("Nonfinite multipole benchmark result");
            const double difference = output(particle, component) - reference(particle, component);
            error_squared += difference * difference;
            reference_squared += reference(particle, component) * reference(particle, component);
            maximum = std::max(maximum, std::abs(difference));
        }
    return {std::sqrt(error_squared / reference_squared), maximum};
}

template <class Kernel>
auto zero_mode_context(const MultipoleData<Kernel::multipole_order>& data,
                       const libewald::PeriodicCell<double>&         cell) ->
    typename Kernel::zero_mode_context_type
{
    typename Kernel::zero_mode_context_type context;
    context.volume = cell.volume();
    for (std::size_t axis = 0; axis < 3; ++axis)
        context.total_dipole(axis) = data.total_dipole[axis];
    return context;
}

struct Run
{
    Timing  timing;
    Metrics metrics;
};

template <std::size_t Rank, Representation Rep>
Run run_cpu(const Options&                        options,
            const MultipoleData<Rank>&            data,
            const libewald::PeriodicCell<double>& cell,
            Method                                method,
            std::size_t                           threads,
            ResultField&                          output,
            const ResultField*                    reference)
{
    using Kernel     = typename Traits<Rank, Rep>::Kernel;
    using SourceType = typename Kernel::source_type;
    (void)sizeof(SourceType);
    const libewald::OpenMPExecutor                                 executor(threads);
    const Kernel                                                   kernel(alpha);
    libewald::VerletNeighborList<double, libewald::OpenMPExecutor> neighbors;
    neighbors.rebuild(cell, data.positions, real_space_cutoff, neighbor_skin, executor);
    const auto& sources = source_for<Rank, Rep>(data);
    const auto  context = zero_mode_context<Kernel>(data, cell);
    using Interpolation = libewald::DynamicBSplineInterpolation<>;
    using FieldKernel   = libewald::FieldKernel<double, libewald::OpenMPExecutor, Interpolation>;
    const std::vector<FieldKernel> kernels{FieldKernel(kernel)};
    const std::array               outputs{libewald::FieldOutput<double>{output.view(), context}};
    Timing                         timing;
    if (method == Method::direct)
    {
        libewald::PreparedPlan plan(
            cell,
            libewald::EwaldCutoffs<double>{real_space_cutoff, reciprocal_cutoff},
            kernels,
            executor);
        auto workspace = plan.make_workspace(executor);
        timing         = measure(options,
                                 executor,
                                 [&]
                                 {
                             plan.evaluate_into(data.positions.view(),
                                                sources.view(),
                                                outputs,
                                                workspace,
                                                libewald::EvaluationNeighbors{neighbors.view()},
                                                executor);
                                 });
    }
    else
    {
        libewald::PreparedPlan plan(cell,
                                    libewald::ParticleMeshParameters<>{
                                        {options.mesh_size, options.mesh_size, options.mesh_size},
                                        reciprocal_cutoff,
                                        real_space_cutoff},
                                    kernels,
                                    libewald::FftwBackend<>(threads),
                                    Interpolation{4},
                                    executor);
        auto                   workspace = plan.make_workspace(executor);
        timing                           = measure(options,
                                                   executor,
                                                   [&]
                                                   {
                             plan.evaluate_into(data.positions.view(),
                                                sources.view(),
                                                outputs,
                                                workspace,
                                                libewald::EvaluationNeighbors{neighbors.view()},
                                                executor);
                                                   });
    }
    return {timing, reference ? compare(output.view(), *reference) : Metrics{}};
}

template <std::size_t Rank, Representation Rep>
Run run_cuda(const Options&                        options,
             const MultipoleData<Rank>&            data,
             const libewald::PeriodicCell<double>& cell,
             Method                                method,
             ResultField&                          host_output,
             const ResultField*                    reference)
{
    using Kernel      = typename Traits<Rank, Rep>::Kernel;
    using SourceField = libewald::detail::field_for_tensor_t<typename Kernel::source_type>;

    const libewald::CudaExecutor executor(0);
    const Kernel                 kernel(alpha);

    const auto&                      sources = source_for<Rank, Rep>(data);
    libewald::CudaHostBuffer<double> host_positions(data.positions.size() *
                                                    PositionField::tensor_size);
    libewald::CudaHostBuffer<double> host_sources(sources.size() * SourceField::tensor_size);
    libewald::CudaHostBuffer<double> host_results(host_output.size() * ResultField::tensor_size);
    std::copy(data.positions.data(),
              data.positions.data() + host_positions.size(),
              host_positions.data());
    std::copy(sources.data(), sources.data() + host_sources.size(), host_sources.data());

    libewald::CudaBuffer<double> device_positions(host_positions.size(), executor);
    libewald::CudaBuffer<double> device_sources(host_sources.size(), executor);
    libewald::CudaBuffer<double> device_results(host_results.size(), executor);
    device_positions.upload_async({host_positions.data(), host_positions.size()}, executor);
    device_sources.upload_async({host_sources.data(), host_sources.size()}, executor);
    executor.synchronize();

    using PositionView  = typename PositionField::const_view_type;
    using SourceStorage = std::remove_cvref_t<decltype(sources)>;
    using SourceView    = typename SourceStorage::const_view_type;
    PositionView                    positions(device_positions.data(), data.positions.size());
    SourceView                      source_view(device_sources.data(), sources.size());
    typename ResultField::view_type result_view(device_results.data(), host_output.size());
    libewald::VerletNeighborList<double, libewald::CudaExecutor> neighbors;
    neighbors.rebuild(cell, positions, real_space_cutoff, neighbor_skin, executor);
    executor.synchronize();
    const auto context  = zero_mode_context<Kernel>(data, cell);
    using Interpolation = libewald::DynamicBSplineInterpolation<>;
    using FieldKernel   = libewald::FieldKernel<double, libewald::CudaExecutor, Interpolation>;
    const std::vector<FieldKernel> kernels{FieldKernel(kernel)};
    const std::array               outputs{libewald::FieldOutput<double>{result_view, context}};
    Timing                         timing;
    if (method == Method::direct)
    {
        libewald::PreparedPlan plan(
            cell,
            libewald::EwaldCutoffs<double>{real_space_cutoff, reciprocal_cutoff},
            kernels,
            executor);
        auto workspace = plan.make_workspace(executor);
        timing         = measure(options,
                                 executor,
                                 [&]
                                 {
                             plan.evaluate_into(libewald::FieldView<const double>(positions),
                                                libewald::FieldView<const double>(source_view),
                                                outputs,
                                                workspace,
                                                libewald::EvaluationNeighbors{neighbors.view()},
                                                executor);
                                 });
    }
    else
    {
        libewald::PreparedPlan plan(cell,
                                    libewald::ParticleMeshParameters<>{
                                        {options.mesh_size, options.mesh_size, options.mesh_size},
                                        reciprocal_cutoff,
                                        real_space_cutoff},
                                    kernels,
                                    libewald::CufftBackend<>{},
                                    Interpolation{4},
                                    executor);
        auto                   workspace = plan.make_workspace(executor);
        timing                           = measure(options,
                                                   executor,
                                                   [&]
                                                   {
                             plan.evaluate_into(libewald::FieldView<const double>(positions),
                                                libewald::FieldView<const double>(source_view),
                                                outputs,
                                                workspace,
                                                libewald::EvaluationNeighbors{neighbors.view()},
                                                executor);
                                                   });
    }
    device_results.download_async({host_results.data(), host_results.size()}, executor);
    executor.synchronize();
    std::copy(host_results.data(), host_results.data() + host_results.size(), host_output.data());
    return {timing, reference ? compare(host_output.view(), *reference) : Metrics{}};
}

struct Row
{
    std::size_t    rank;
    Representation representation;
    Method         method;
    std::string    backend;
    std::size_t    threads;
    std::size_t    source_components;
    Timing         timing;
    Metrics        metrics;
};

template <std::size_t Rank, Representation Rep>
Row add_run(const Options&                        options,
            const MultipoleData<Rank>&            data,
            const libewald::PeriodicCell<double>& cell,
            Method                                method,
            const ResultField&                    reference,
            std::string                           backend,
            std::size_t                           threads,
            std::vector<Row>&                     rows)
{
    ResultField output(data.positions.size());
    const Run   run =
        backend == "cuda"
            ? run_cuda<Rank, Rep>(options, data, cell, method, output, &reference)
            : run_cpu<Rank, Rep>(options, data, cell, method, threads, output, &reference);
    using Kernel = typename Traits<Rank, Rep>::Kernel;
    Row row{Rank,
            Rep,
            method,
            std::move(backend),
            threads,
            Kernel::source_type::size,
            run.timing,
            run.metrics};
    rows.push_back(row);
    std::cout << "method=" << method_name(method) << " rank=" << Rank
              << " representation=" << representation_name(Rep)
              << " backend=" << rows.back().backend << " threads=" << threads
              << " median=" << run.timing.median * 1000.0 << " ms"
              << " relative_l2=" << run.metrics.relative_l2 << '\n';
    return row;
}

template <std::size_t Rank>
void run_rank(const Options&                        options,
              const libewald::PeriodicCell<double>& cell,
              std::vector<Row>&                     rows)
{
    const auto  data = make_data<Rank>(options.particles, cell.lattice()(0, 0));
    ResultField reference(options.particles);
    const Run   reference_run = run_cpu<Rank, Representation::cartesian>(
        options, data, cell, Method::direct, 1, reference, nullptr);
    rows.push_back({Rank,
                    Representation::cartesian,
                    Method::direct,
                    "openmp",
                    1,
                    Traits<Rank, Representation::cartesian>::Kernel::source_type::size,
                    reference_run.timing,
                    {}});
    std::cout << "method=direct rank=" << Rank << " representation=cartesian"
              << " backend=openmp threads=1"
              << " median=" << reference_run.timing.median * 1000.0 << " ms relative_l2=0\n";

    for (std::size_t threads = 1; threads <= options.cpu_threads; ++threads)
    {
        if (threads != 1)
            add_run<Rank, Representation::cartesian>(
                options, data, cell, Method::direct, reference, "openmp", threads, rows);
        add_run<Rank, Representation::cartesian>(
            options, data, cell, Method::particle_mesh, reference, "openmp", threads, rows);
        add_run<Rank, Representation::symmetric>(
            options, data, cell, Method::direct, reference, "openmp", threads, rows);
        add_run<Rank, Representation::symmetric>(
            options, data, cell, Method::particle_mesh, reference, "openmp", threads, rows);
        add_run<Rank, Representation::tesseral>(
            options, data, cell, Method::direct, reference, "openmp", threads, rows);
        add_run<Rank, Representation::tesseral>(
            options, data, cell, Method::particle_mesh, reference, "openmp", threads, rows);
    }
    add_run<Rank, Representation::cartesian>(
        options, data, cell, Method::direct, reference, "cuda", 0, rows);
    add_run<Rank, Representation::cartesian>(
        options, data, cell, Method::particle_mesh, reference, "cuda", 0, rows);
    add_run<Rank, Representation::symmetric>(
        options, data, cell, Method::direct, reference, "cuda", 0, rows);
    add_run<Rank, Representation::symmetric>(
        options, data, cell, Method::particle_mesh, reference, "cuda", 0, rows);
    add_run<Rank, Representation::tesseral>(
        options, data, cell, Method::direct, reference, "cuda", 0, rows);
    add_run<Rank, Representation::tesseral>(
        options, data, cell, Method::particle_mesh, reference, "cuda", 0, rows);
}

void write_csv(const Options& options, const std::vector<Row>& rows)
{
    if (!options.output.parent_path().empty())
        std::filesystem::create_directories(options.output.parent_path());
    std::ofstream csv(options.output);
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv << std::setprecision(17)
        << "method,rank,representation,backend,threads,particles,source_components,result_"
           "components,"
           "mesh_size,spline_order,median_seconds,minimum_seconds,"
           "relative_l2_vs_cartesian_cpu1,max_abs_error,alpha,real_cutoff,reciprocal_cutoff,"
           "neighbor_skin,repeats,warmups,seed\n";
    for (const auto& row : rows)
    {
        csv << method_name(row.method) << ',' << row.rank << ','
            << representation_name(row.representation) << ',' << row.backend << ',' << row.threads
            << ',' << options.particles << ',' << row.source_components << ",3,"
            << options.mesh_size << ',' << spline_order << ',' << row.timing.median << ','
            << row.timing.minimum << ',' << row.metrics.relative_l2 << ',' << row.metrics.maximum
            << ',' << alpha << ',' << real_space_cutoff << ',' << reciprocal_cutoff << ','
            << neighbor_skin << ',' << options.repeats << ',' << options.warmups << ',' << seed
            << '\n';
    }
}
}  // namespace

int main(int argc, char** argv)
{
    try
    {
        const auto options      = parse_options(argc, argv);
        int        device_count = 0;
        libewald::detail::check_cuda(cudaGetDeviceCount(&device_count));
        if (device_count == 0) throw std::runtime_error("No CUDA device is available");

        const double cell_length = 6.0 * std::cbrt(static_cast<double>(options.particles) / 32.0);
        libewald::Tensor<double, 3, 3> lattice;
        for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = cell_length;
        const libewald::PeriodicCell<double> cell(lattice);
        std::vector<Row>                     rows;
        run_rank<0>(options, cell, rows);
#if LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER >= 1
        run_rank<1>(options, cell, rows);
#endif
#if LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER >= 2
        run_rank<2>(options, cell, rows);
#endif
#if LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER >= 3
        run_rank<3>(options, cell, rows);
#endif
#if LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER >= 4
        run_rank<4>(options, cell, rows);
#endif
        write_csv(options, rows);
        std::cout << "CSV: " << options.output << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
