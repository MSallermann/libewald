/** Source-count scaling of the public prepared PME API. */
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>

#include "pme_scaling/options.hpp"
#ifdef PME_SCALING_CUDA
#include <libewald/execution/cuda.hpp>
#endif
#include <charconv>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string_view>
#ifdef _OPENMP
// Match the runtime declarations used by libewald/execution/host.hpp.
extern "C" void omp_set_dynamic(int);
extern "C" int  omp_get_num_threads();
#endif

namespace pme_scaling
{
std::size_t integer(std::string_view text)
{
    std::size_t value{};
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("Expected a nonnegative integer: " + std::string(text));
    return value;
}
std::vector<std::size_t> list(std::string_view text)
{
    std::vector<std::size_t> values;
    while (true)
    {
        const auto comma = text.find(',');
        values.push_back(integer(text.substr(0, comma)));
        if (comma == std::string_view::npos) break;
        text.remove_prefix(comma + 1);
    }
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    return values;
}
Options parse_options(int argc, char** argv)
{
    Options options;
#ifdef PME_SCALING_CUDA
    options.backend = "both";
#endif
    for (int i = 1; i < argc; ++i)
    {
        const std::string option = argv[i];
        if (option == "--help")
        {
            std::cout
                << "Usage: benchmark_pme_scaling [options]\n"
                   "  --accuracy         Also compare CPU float and direct double (N <= 128)\n"
                   "  --sources LIST     Source counts (128,512,2048)\n"
                   "  --ranks LIST       Multipole ranks (0,1,2,3,4,5)\n"
                   "  --backend NAME     cpu, gpu, or both (both in CUDA builds)\n"
                   "  --threads N        CPU/FFTW threads (4)\n"
                   "  --warmups N        Untimed evaluations (2; zero allowed)\n"
                   "  --repeats N        Timed evaluations (7)\n"
                   "  --output PATH      CSV (benchmark/results/pme_scaling.csv)\n";
            std::exit(0);
        }
        if (option == "--accuracy")
        {
            options.accuracy = true;
            continue;
        }
        if (++i == argc) throw std::invalid_argument("Missing value for " + option);
        const std::string value = argv[i];
        if (option == "--sources")
            options.counts = list(value);
        else if (option == "--ranks")
            options.ranks = list(value);
        else if (option == "--backend")
            options.backend = value;
        else if (option == "--threads")
            options.threads = integer(value);
        else if (option == "--warmups")
            options.warmups = integer(value);
        else if (option == "--repeats")
            options.repeats = integer(value);
        else if (option == "--output")
            options.output = value;
        else
            throw std::invalid_argument("Unknown option: " + option);
    }
    if (!options.threads || !options.repeats || options.counts.front() < 2 ||
        options.ranks.back() > 5)
        throw std::invalid_argument(
            "Require sources >= 2, ranks 0..5, positive threads and repeats");
    if (options.backend != "cpu" && options.backend != "gpu" && options.backend != "both")
        throw std::invalid_argument("Backend must be cpu, gpu, or both");
#ifndef PME_SCALING_CUDA
    if (options.backend != "cpu")
        throw std::invalid_argument("Rebuild with LIBEWALD_ENABLE_CUDA=ON for GPU benchmarks");
#endif
    if (options.accuracy && (options.counts.back() > 128 || options.backend == "gpu"))
        throw std::invalid_argument("--accuracy requires sources <= 128 and backend cpu or both");
    return options;
}

// Keep physical density and mesh spacing approximately constant as N grows.
// Smooth even grid extents make both FFTW and cuFFT efficient without large
// power-of-two jumps. The minimum grid supports spline order six.
std::size_t mesh_extent(double length)
{
    auto extent = std::max<std::size_t>(8, static_cast<std::size_t>(std::ceil(2 * length)));
    for (;; ++extent)
    {
        auto remainder = extent;
        for (auto factor : {2, 3, 5})
            while (remainder % factor == 0) remainder /= factor;
        if (remainder == 1 && extent % 2 == 0) return extent;
    }
}
}  // namespace pme_scaling

int main(int argc, char** argv)
{
    using namespace pme_scaling;
    try
    {
        auto options = parse_options(argc, argv);
#ifdef _OPENMP
        omp_set_dynamic(0);
        int actual_threads = 0;
#pragma omp parallel num_threads(options.threads)
        {
#pragma omp single
            actual_threads = omp_get_num_threads();
        }
        if (options.backend != "gpu" && actual_threads != static_cast<int>(options.threads))
            throw std::runtime_error("OpenMP did not supply the requested thread count");
#endif
#ifdef PME_SCALING_CUDA
        if (options.backend != "cpu")
        {
            int count = 0;
            libewald::execution::check_cuda(cudaGetDeviceCount(&count));
            if (!count) throw std::runtime_error("No CUDA device available; use --backend cpu");
            cudaDeviceProp properties{};
            libewald::execution::check_cuda(cudaGetDeviceProperties(&properties, 0));
            std::cout << "GPU: " << properties.name << " (float32)\n";
        }
#endif
        const auto parent = std::filesystem::path(options.output).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        std::ofstream csv(options.output);
        csv.exceptions(std::ios::badbit | std::ios::failbit);
        csv << std::setprecision(17)
            << "sources,rank,representation,backend,precision,threads,workload,source_components,"
               "mesh_size,cell_length,spline_order,median_seconds,minimum_seconds,"
               "bundle_relative_l2,bundle_speedup,alpha,real_cutoff,reciprocal_cutoff,"
               "neighbor_skin,warmups,repeats,seed\n";
        if (options.accuracy || options.backend == "both")
        {
            std::ofstream accuracy_csv(options.output + ".accuracy.csv");
            accuracy_csv.exceptions(std::ios::badbit | std::ios::failbit);
            accuracy_csv << "sources,rank,representation,comparison,derivative_order,relative_l2,"
                            "max_abs_error,reference_max_abs\n";
        }
        constexpr std::array<Runner, 6> runners{rank0, rank1, rank2, rank3, rank4, rank5};
        for (auto count : options.counts)
        {
            options.particles = count;
            options.length    = 6 * std::cbrt(static_cast<double>(count) / 32);
            options.mesh      = mesh_extent(options.length);
            for (auto rank : options.ranks) runners[rank](options, csv);
        }
        std::cout << "CSV: " << options.output << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
