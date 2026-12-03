/**
 * @file benchmark_particle_mesh.cpp
 * @brief Steady-state direct and particle-mesh Ewald benchmark.
 *
 * Plans, workspaces, translations, and result fields are prepared before
 * timing starts. This measures repeated C++ evaluations rather than setup
 * work in the convenience APIs.
 */

#include <algorithm>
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
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald_plan.hpp>
#include <libewald/ewald_sum.hpp>
#include <libewald/execution.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/neighbor_list.hpp>
#include <libewald/particle_mesh_ewald_sum.hpp>
#include <libewald/tensor_field.hpp>
#include <limits>
#include <numeric>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace
{
using Clock = std::chrono::steady_clock;

struct Options
{
    std::vector<std::size_t> particle_counts{32, 64, 128};
    std::vector<double>      mesh_multipliers{2.0, 3.0, 4.0};
    std::vector<std::size_t> spline_orders{2, 4, 6};
    std::size_t              repeats            = 3;
    std::size_t              warmups            = 1;
    std::uint64_t            seed               = 2026;
    std::size_t              thread_count       = 0;
    double                   cell_length        = 6.0;
    double                   minimum_separation = 0.4;
    double                   alpha              = 0.7;
    double                   real_cutoff        = 5.0;
    double                   reciprocal_cutoff  = 3.5;
    double                   neighbor_skin      = 0.5;
    std::string              output             = "benchmark/results/particle_mesh_cpp.csv";
};

struct Timing
{
    double median  = 0.0;
    double minimum = 0.0;
};

struct Row
{
    std::string method;
    std::size_t particles         = 0;
    std::size_t mesh_size         = 0;
    double      mesh_multiplier   = 0.0;
    std::size_t spline_order      = 0;
    double      median_seconds    = 0.0;
    double      minimum_seconds   = 0.0;
    double      speedup_vs_direct = 1.0;
    double      cell_length       = 0.0;
};

[[nodiscard]] std::string usage()
{
    return R"(Usage: benchmark_particle_mesh [options]

Options:
  --particle-counts LIST    Comma-separated counts (default: 32,64,128)
  --mesh-multipliers LIST   Comma-separated multiples of the per-cell Nyquist-minimum mesh
                            (default: 2,3,4)
  --spline-orders LIST      Comma-separated B-spline orders (default: 2,4,6)
  --repeats N               Timed evaluations per case (default: 3)
  --warmups N               Untimed evaluations per case (default: 1)
  --seed N                  Random configuration seed (default: 2026)
  --threads N               OpenMP threads; zero uses the runtime default
  --cell-length X           Cell length at the smallest particle count (default: 6.0)
  --minimum-separation X    Periodic particle separation (default: 0.4)
  --alpha X                 Ewald splitting parameter (default: 0.7)
  --real-cutoff X           Real-space cutoff (default: 5.0)
  --reciprocal-cutoff X     Reciprocal-space cutoff (default: 3.5)
  --neighbor-skin X         Verlet neighbor-list skin (default: 0.5)
  --output PATH             CSV output path
  --help                    Show this message
)";
}

template <class Integer>
[[nodiscard]] Integer parse_integer(std::string_view text, std::string_view option)
{
    Integer     value{};
    const auto* begin  = text.data();
    const auto* end    = begin + text.size();
    const auto  result = std::from_chars(begin, end, value);
    if (result.ec != std::errc{} || result.ptr != end)
    {
        throw std::invalid_argument("invalid value for " + std::string(option) + ": " +
                                    std::string(text));
    }
    return value;
}

[[nodiscard]] double parse_double(std::string_view text, std::string_view option)
{
    std::string  value(text);
    std::size_t  consumed = 0;
    const double result   = std::stod(value, &consumed);
    if (consumed != value.size() || !std::isfinite(result))
    {
        throw std::invalid_argument("invalid value for " + std::string(option) + ": " + value);
    }
    return result;
}

template <class Integer>
[[nodiscard]] std::vector<Integer> parse_list(std::string_view text, std::string_view option)
{
    std::vector<Integer> values;
    std::size_t          begin = 0;
    while (begin < text.size())
    {
        const std::size_t separator = text.find(',', begin);
        const std::size_t end       = separator == std::string_view::npos ? text.size() : separator;
        if (end == begin)
        {
            throw std::invalid_argument("empty value in " + std::string(option));
        }
        values.push_back(parse_integer<Integer>(text.substr(begin, end - begin), option));
        begin = separator == std::string_view::npos ? text.size() : separator + 1;
    }
    if (values.empty())
    {
        throw std::invalid_argument("empty value for " + std::string(option));
    }
    return values;
}

[[nodiscard]] std::vector<double> parse_double_list(std::string_view text, std::string_view option)
{
    std::vector<double> values;
    std::size_t         begin = 0;
    while (begin < text.size())
    {
        const std::size_t separator = text.find(',', begin);
        const std::size_t end       = separator == std::string_view::npos ? text.size() : separator;
        if (end == begin)
        {
            throw std::invalid_argument("empty value in " + std::string(option));
        }
        values.push_back(parse_double(text.substr(begin, end - begin), option));
        begin = separator == std::string_view::npos ? text.size() : separator + 1;
    }
    if (values.empty())
    {
        throw std::invalid_argument("empty value for " + std::string(option));
    }
    return values;
}

[[nodiscard]] std::string next_argument(int argc, char** argv, int& index)
{
    if (index + 1 >= argc)
    {
        throw std::invalid_argument("missing value for " + std::string(argv[index]));
    }
    return argv[++index];
}

[[nodiscard]] Options parse_options(int argc, char** argv)
{
    Options options;
    for (int index = 1; index < argc; ++index)
    {
        const std::string_view argument = argv[index];
        if (argument == "--help")
        {
            std::cout << usage();
            std::exit(0);
        }
        if (argument == "--particle-counts")
        {
            options.particle_counts =
                parse_list<std::size_t>(next_argument(argc, argv, index), argument);
        }
        else if (argument == "--mesh-multipliers")
        {
            options.mesh_multipliers =
                parse_double_list(next_argument(argc, argv, index), argument);
        }
        else if (argument == "--spline-orders")
        {
            options.spline_orders =
                parse_list<std::size_t>(next_argument(argc, argv, index), argument);
        }
        else if (argument == "--repeats")
        {
            options.repeats =
                parse_integer<std::size_t>(next_argument(argc, argv, index), argument);
        }
        else if (argument == "--warmups")
        {
            options.warmups =
                parse_integer<std::size_t>(next_argument(argc, argv, index), argument);
        }
        else if (argument == "--seed")
        {
            options.seed = parse_integer<std::uint64_t>(next_argument(argc, argv, index), argument);
        }
        else if (argument == "--threads")
        {
            options.thread_count =
                parse_integer<std::size_t>(next_argument(argc, argv, index), argument);
        }
        else if (argument == "--cell-length")
        {
            options.cell_length = parse_double(next_argument(argc, argv, index), argument);
        }
        else if (argument == "--minimum-separation")
        {
            options.minimum_separation = parse_double(next_argument(argc, argv, index), argument);
        }
        else if (argument == "--alpha")
        {
            options.alpha = parse_double(next_argument(argc, argv, index), argument);
        }
        else if (argument == "--real-cutoff")
        {
            options.real_cutoff = parse_double(next_argument(argc, argv, index), argument);
        }
        else if (argument == "--reciprocal-cutoff")
        {
            options.reciprocal_cutoff = parse_double(next_argument(argc, argv, index), argument);
        }
        else if (argument == "--neighbor-skin")
        {
            options.neighbor_skin = parse_double(next_argument(argc, argv, index), argument);
        }
        else if (argument == "--output")
        {
            options.output = next_argument(argc, argv, index);
        }
        else
        {
            throw std::invalid_argument("unknown option: " + std::string(argument));
        }
    }

    auto validate_positive = [](double value, std::string_view name)
    {
        if (!(value > 0.0) || !std::isfinite(value))
        {
            throw std::invalid_argument(std::string(name) + " must be positive and finite");
        }
    };
    if (options.particle_counts.empty() ||
        std::ranges::any_of(options.particle_counts, [](std::size_t count) { return count < 2; }))
    {
        throw std::invalid_argument("particle counts must be at least 2");
    }
    if (options.mesh_multipliers.empty() ||
        std::ranges::any_of(options.mesh_multipliers,
                            [](double multiplier) { return multiplier < 1.0; }))
    {
        throw std::invalid_argument("mesh multipliers must be at least 1");
    }
    if (options.spline_orders.empty() ||
        std::ranges::any_of(options.spline_orders,
                            [](std::size_t order) { return order == 0 || order > 8; }))
    {
        throw std::invalid_argument("spline orders must be between 1 and 8");
    }
    if (options.repeats == 0)
    {
        throw std::invalid_argument("repeats must be positive");
    }
    validate_positive(options.cell_length, "cell length");
    validate_positive(options.minimum_separation, "minimum separation");
    validate_positive(options.alpha, "alpha");
    validate_positive(options.real_cutoff, "real cutoff");
    validate_positive(options.reciprocal_cutoff, "reciprocal cutoff");
    validate_positive(options.neighbor_skin, "neighbor skin");
    return options;
}

[[nodiscard]] libewald::GridShape scaled_grid(const libewald::GridShape& minimum_grid,
                                              double                     multiplier)
{
    const auto scale_extent = [multiplier](std::size_t extent)
    {
        const double scaled = std::ceil(multiplier * static_cast<double>(extent));
        if (!std::isfinite(scaled) ||
            scaled > static_cast<double>(std::numeric_limits<std::size_t>::max()))
        {
            throw std::length_error("Scaled FFT grid extent exceeds size_t");
        }
        return std::max<std::size_t>(2, static_cast<std::size_t>(scaled));
    };
    return {.x = scale_extent(minimum_grid.x),
            .y = scale_extent(minimum_grid.y),
            .z = scale_extent(minimum_grid.z)};
}

[[nodiscard]] libewald::TensorField<double, 3> make_positions(std::size_t   count,
                                                              std::uint64_t seed,
                                                              double        cell_length,
                                                              double        minimum_separation)
{
    libewald::TensorField<double, 3>       positions(count);
    std::mt19937_64                        generator(seed + count);
    std::uniform_real_distribution<double> uniform(0.0, cell_length);
    const double minimum_squared = minimum_separation * minimum_separation;

    for (std::size_t particle = 0; particle < count; ++particle)
    {
        bool placed = false;
        for (std::size_t attempt = 0; attempt < 10000 && !placed; ++attempt)
        {
            const double x = uniform(generator);
            const double y = uniform(generator);
            const double z = uniform(generator);
            placed         = true;
            for (std::size_t previous = 0; previous < particle; ++previous)
            {
                double dx = x - positions(previous, 0);
                double dy = y - positions(previous, 1);
                double dz = z - positions(previous, 2);
                dx -= cell_length * std::round(dx / cell_length);
                dy -= cell_length * std::round(dy / cell_length);
                dz -= cell_length * std::round(dz / cell_length);
                if (dx * dx + dy * dy + dz * dz < minimum_squared)
                {
                    placed = false;
                    break;
                }
            }
            if (placed)
            {
                positions(particle, 0) = x;
                positions(particle, 1) = y;
                positions(particle, 2) = z;
            }
        }
        if (!placed)
        {
            throw std::runtime_error("could not place particles; reduce the minimum separation");
        }
    }
    return positions;
}

[[nodiscard]] libewald::TensorField<double> make_charges(std::size_t count, std::uint64_t seed)
{
    libewald::TensorField<double>    charges(count);
    std::mt19937_64                  generator(seed + count);
    std::normal_distribution<double> normal;
    double                           sum = 0.0;
    for (std::size_t particle = 0; particle < count; ++particle)
    {
        charges(particle) = normal(generator);
        sum += charges(particle);
    }
    const double mean = sum / static_cast<double>(count);
    for (std::size_t particle = 0; particle < count; ++particle)
    {
        charges(particle) -= mean;
    }
    double residual = std::accumulate(charges.data(), charges.data() + count, 0.0);
    charges(count - 1) -= residual;
    return charges;
}

template <class Callable>
[[nodiscard]] Timing time_call(const Callable& callable, std::size_t warmups, std::size_t repeats)
{
    for (std::size_t iteration = 0; iteration < warmups; ++iteration)
    {
        callable();
    }
    std::vector<double> samples;
    samples.reserve(repeats);
    for (std::size_t iteration = 0; iteration < repeats; ++iteration)
    {
        const auto start = Clock::now();
        callable();
        const auto stop = Clock::now();
        samples.push_back(std::chrono::duration<double>(stop - start).count());
    }
    std::sort(samples.begin(), samples.end());
    const auto   middle = samples.size() / 2;
    const double median =
        samples.size() % 2 == 0 ? 0.5 * (samples[middle - 1] + samples[middle]) : samples[middle];
    return Timing{.median = median, .minimum = samples.front()};
}

template <class Field>
[[nodiscard]] double checksum(const Field& field)
{
    double result = 0.0;
    for (std::size_t index = 0; index < field.size(); ++index)
    {
        result += field[index]();
    }
    return result;
}

template <std::size_t Order>
Row benchmark_particle_mesh(const libewald::PeriodicCell&           cell,
                            const libewald::CoulombPotentialKernel& kernel,
                            const libewald::EwaldCutoffs&           cutoffs,
                            const libewald::TensorField<double, 3>& positions,
                            const libewald::TensorField<double>&    charges,
                            const libewald::VerletNeighborList&     neighbors,
                            const libewald::GridShape&              grid,
                            double                                  mesh_multiplier,
                            std::size_t                             warmups,
                            std::size_t                             repeats,
                            const libewald::OpenMPExecutor&         executor,
                            double                                  direct_median,
                            double                                  cell_length)
{
    using Interpolation = libewald::BSplineMeshInterpolation<Order>;
    using Plan          = libewald::
        ParticleMeshPlan<libewald::CoulombPotentialKernel, libewald::FftwBackend, Interpolation>;
    using Workspace = libewald::ParticleMeshWorkspace<libewald::CoulombPotentialKernel,
                                                      libewald::FftwBackend,
                                                      Interpolation>;

    const Plan                    plan(cell,
                                       kernel,
                                       libewald::ParticleMeshParameters{
                                           .grid                    = grid,
                                           .reciprocal_space_cutoff = cutoffs.reciprocal_space,
                                       },
                                       libewald::FftwBackend{executor.concurrency()},
                                       Interpolation{});
    Workspace                     workspace(plan, executor.concurrency());
    libewald::TensorField<double> result(positions.size());
    const libewald::CoulombPotentialKernel::zero_mode_context_type zero_mode{};
    const auto                                                     real_space_translations =
        libewald::real_space_lattice_translations(cell, cutoffs.real_space);
    const auto timing = time_call(
        [&]
        {
            libewald::particle_mesh_ewald_sum_into_with_translations(plan,
                                                                     cutoffs.real_space,
                                                                     real_space_translations,
                                                                     positions,
                                                                     charges,
                                                                     result.view(),
                                                                     zero_mode,
                                                                     workspace,
                                                                     neighbors,
                                                                     executor);
        },
        warmups,
        repeats);
    static volatile double sink = 0.0;
    sink += checksum(result);
    const double speedup = direct_median / timing.median;
    return Row{
        .method            = "particle_mesh",
        .particles         = positions.size(),
        .mesh_size         = grid.x,
        .mesh_multiplier   = mesh_multiplier,
        .spline_order      = Order,
        .median_seconds    = timing.median,
        .minimum_seconds   = timing.minimum,
        .speedup_vs_direct = speedup,
        .cell_length       = cell_length,
    };
}

template <class Callable>
Row dispatch_order(std::size_t order, Callable&& callable)
{
    switch (order)
    {
        case 1:
            return callable(std::integral_constant<std::size_t, 1>{});
        case 2:
            return callable(std::integral_constant<std::size_t, 2>{});
        case 3:
            return callable(std::integral_constant<std::size_t, 3>{});
        case 4:
            return callable(std::integral_constant<std::size_t, 4>{});
        case 5:
            return callable(std::integral_constant<std::size_t, 5>{});
        case 6:
            return callable(std::integral_constant<std::size_t, 6>{});
        case 7:
            return callable(std::integral_constant<std::size_t, 7>{});
        case 8:
            return callable(std::integral_constant<std::size_t, 8>{});
        default:
            throw std::invalid_argument("spline orders must be between 1 and 8");
    }
}

void write_csv(const std::string&      path,
               const std::vector<Row>& rows,
               const Options&          options,
               std::string_view        thread_count)
{
    const std::filesystem::path output_path(path);
    if (!output_path.parent_path().empty())
    {
        std::filesystem::create_directories(output_path.parent_path());
    }
    std::ofstream output(path);
    if (!output)
    {
        throw std::runtime_error("could not open benchmark output: " + path);
    }
    output
        << "method,particles,mesh_size,mesh_multiplier,spline_order,median_seconds,minimum_seconds,"
           "speedup_vs_direct,seed,cell_length,alpha,real_cutoff,reciprocal_cutoff,"
           "neighbor_skin,repeats,warmups,omp_num_threads\n";
    output << std::setprecision(17);
    for (const auto& row : rows)
    {
        output << row.method << ',' << row.particles << ',';
        if (row.method == "direct")
        {
            output << ",,,";
        }
        else
        {
            output << row.mesh_size << ',' << row.mesh_multiplier << ',' << row.spline_order << ',';
        }
        output << row.median_seconds << ',' << row.minimum_seconds << ',' << row.speedup_vs_direct
               << ',' << options.seed << ',' << row.cell_length << ',' << options.alpha << ','
               << options.real_cutoff << ',' << options.reciprocal_cutoff << ',' << options.repeats
               << ',' << options.neighbor_skin << ',' << options.warmups << ',' << thread_count
               << '\n';
    }
}

void print_row(const Row& row)
{
    std::cout << std::left << std::setw(14) << row.method << std::right << std::setw(10)
              << row.particles << std::setw(7) << (row.method == "direct" ? 0 : row.mesh_size)
              << std::setw(7) << (row.method == "direct" ? 0 : row.spline_order) << std::scientific
              << std::setprecision(5) << std::setw(15) << row.median_seconds << std::setw(15)
              << row.minimum_seconds << std::fixed << std::setprecision(3) << std::setw(18)
              << row.speedup_vs_direct << '\n';
}

int run(const Options& options)
{
    const libewald::CoulombPotentialKernel kernel(options.alpha);
    const libewald::EwaldCutoffs           cutoffs{
        .real_space       = options.real_cutoff,
        .reciprocal_space = options.reciprocal_cutoff,
    };
    const libewald::OpenMPExecutor executor(options.thread_count);
    const std::size_t              worker_count = executor.concurrency();
    const std::string              thread_count = std::to_string(worker_count);
    std::vector<Row>               rows;
    const std::size_t reference_count = *std::ranges::min_element(options.particle_counts);

    std::cout << "OpenMP executor workers: " << worker_count
              << " (FFTW uses the configured count; scatter uses private worker grids)\n";
    std::cout << " method       particles   mesh  order   median [s]    minimum [s]  "
                 "speedup vs direct\n";
    for (const std::size_t count : options.particle_counts)
    {
        const double cell_length =
            options.cell_length *
            std::cbrt(static_cast<double>(count) / static_cast<double>(reference_count));
        libewald::PeriodicCell::matrix_type lattice;
        lattice(0, 0) = cell_length;
        lattice(1, 1) = cell_length;
        lattice(2, 2) = cell_length;
        const libewald::PeriodicCell cell(lattice);
        const auto                   positions =
            make_positions(count, options.seed, cell_length, options.minimum_separation);
        const auto                   charges = make_charges(count, options.seed);
        libewald::VerletNeighborList neighbors;
        neighbors.rebuild(cell, positions, options.real_cutoff, options.neighbor_skin, executor);
        const libewald::EwaldPlan direct_plan(cell, kernel, cutoffs);
        libewald::EwaldWorkspace<libewald::CoulombPotentialKernel> direct_workspace(
            count, executor.concurrency());
        libewald::TensorField<double>                                  direct_result(count);
        const libewald::CoulombPotentialKernel::zero_mode_context_type zero_mode{};
        const auto                                                     direct_timing = time_call(
            [&]
            {
                libewald::ewald_sum_into(direct_plan,
                                         positions,
                                         charges,
                                         direct_result.view(),
                                         zero_mode,
                                         direct_workspace,
                                         neighbors,
                                         executor);
            },
            options.warmups,
            options.repeats);
        static volatile double sink = 0.0;
        sink += checksum(direct_result);

        const Row direct_row{
            .method            = "direct",
            .particles         = count,
            .median_seconds    = direct_timing.median,
            .minimum_seconds   = direct_timing.minimum,
            .speedup_vs_direct = 1.0,
            .cell_length       = cell_length,
        };
        rows.push_back(direct_row);
        print_row(direct_row);

        const auto minimum_grid =
            libewald::minimum_particle_mesh_grid(cell, options.reciprocal_cutoff);
        for (const double mesh_multiplier : options.mesh_multipliers)
        {
            const auto grid = scaled_grid(minimum_grid, mesh_multiplier);
            for (const std::size_t order : options.spline_orders)
            {
                const Row row = dispatch_order(
                    order,
                    [&]<std::size_t Order>(std::integral_constant<std::size_t, Order>)
                    {
                        return benchmark_particle_mesh<Order>(cell,
                                                              kernel,
                                                              cutoffs,
                                                              positions,
                                                              charges,
                                                              neighbors,
                                                              grid,
                                                              mesh_multiplier,
                                                              options.warmups,
                                                              options.repeats,
                                                              executor,
                                                              direct_timing.median,
                                                              cell_length);
                    });
                rows.push_back(row);
                print_row(row);
            }
        }
    }
    write_csv(options.output, rows, options, thread_count);
    std::cout << "Wrote " << options.output << '\n';
    return 0;
}
}  // namespace

int main(int argc, char** argv)
{
    try
    {
        return run(parse_options(argc, argv));
    }
    catch (const std::exception& error)
    {
        std::cerr << "benchmark_particle_mesh: " << error.what() << "\n\n" << usage();
        return 2;
    }
}
