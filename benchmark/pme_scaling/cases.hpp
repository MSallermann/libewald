#pragma once
#include <fstream>
#include <iomanip>
#include <iostream>
#include <libewald/ewald/spatial_derivatives.hpp>

#include "data.hpp"
#include "evaluation.hpp"
#include "timing.hpp"
namespace pme_scaling
{
inline void write_row(std::ostream&  csv,
                      const Options& options,
                      std::size_t    rank,
                      Representation rep,
                      const char*    backend,
                      const char*    precision,
                      const char*    workload,
                      std::size_t    components,
                      Timing         timing,
                      double         error,
                      double         speedup)
{
    csv << options.particles << ',' << rank << ',' << name(rep) << ',' << backend << ','
        << precision << ',' << (std::string(backend) == "cpu" ? options.threads : 0) << ','
        << workload << ',' << components << ',' << options.mesh << ',' << options.length << ','
        << spline_order << ',' << timing.median << ',' << timing.minimum << ',' << error << ','
        << speedup << ',' << alpha << ',' << real_cutoff << ',' << reciprocal_cutoff << ',' << skin
        << ',' << options.warmups << ',' << options.repeats << ',' << seed << '\n';
    csv.flush();
    std::cout << "N=" << options.particles << " rank=" << rank << ' ' << name(rep) << ' ' << backend
              << ' ' << workload << " median=" << timing.median * 1000 << " ms\n";
}

struct Results
{
    std::vector<double> mesh;
    std::vector<double> direct;
};

inline void write_accuracy(const Options&             options,
                           std::size_t                rank,
                           Representation             representation,
                           const char*                comparison,
                           const std::vector<double>& values,
                           const std::vector<double>& reference)
{
    std::ofstream csv(options.output + ".accuracy.csv", std::ios::app);
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << std::setprecision(17);
    constexpr std::array<std::size_t, 4> offsets{0, 1, 4, 10};
    for (std::size_t order = 0; order <= 2; ++order)
    {
        double error_squared = 0, reference_squared = 0, maximum_error = 0, maximum_reference = 0;
        for (std::size_t particle = 0; particle < options.particles; ++particle)
            for (std::size_t component = offsets[order]; component < offsets[order + 1];
                 ++component)
            {
                const auto   index      = particle * 10 + component;
                const double difference = values[index] - reference[index];
                if (!std::isfinite(values[index]) || !std::isfinite(reference[index]))
                    throw std::runtime_error("Nonfinite accuracy reference");
                error_squared += difference * difference;
                reference_squared += reference[index] * reference[index];
                maximum_error     = std::max(maximum_error, std::abs(difference));
                maximum_reference = std::max(maximum_reference, std::abs(reference[index]));
            }
        csv << options.particles << ',' << rank << ',' << name(representation) << ',' << comparison
            << ',' << order << ',' << std::sqrt(error_squared / std::max(reference_squared, 1e-300))
            << ',' << maximum_error << ',' << maximum_reference << '\n';
    }
}

template <std::size_t    Rank,
          Representation RepresentationValue,
          class Real,
          class Executor,
          class Backend>
Results run_case(const Options&             options,
                 const MultipoleData<Rank>& data,
                 const Executor&            executor,
                 Backend                    backend,
                 std::ostream&              csv)
{
    using Base               = KernelFor<Rank, RepresentationValue, Real>;
    using Bundle             = libewald::SpatialDerivativeBundle<Base, 2>;
    using PreparedEvaluation = Evaluation<Real, Executor, Backend>;
    using FieldKernel        = typename PreparedEvaluation::FieldKernel;
    const Base                   base{Real(alpha)};
    const auto                   gradient = base.template spatial_derivative<1>();
    const auto                   hessian  = base.template spatial_derivative<2>();
    const Bundle                 bundle{base};
    libewald::Tensor<Real, 3, 3> lattice;
    for (std::size_t a = 0; a < 3; ++a) lattice(a, a) = Real(options.length);
    const libewald::PeriodicCell<Real> cell(lattice);
    const auto&                        input = source_for<Rank, RepresentationValue>(data);
    Storage<Real, Executor>            positions(options.particles * 3, executor),
        sources(options.particles * Base::source_type::size, executor);
    std::copy(data.positions.data(),
              data.positions.data() + positions.host.size(),
              positions.host.data());
    std::copy(input.data(), input.data() + sources.host.size(), sources.host.data());
    positions.upload(executor);
    sources.upload(executor);
    const auto position_view =
        view<const Real>(positions.data(), options.particles, std::array<std::size_t, 1>{3});
    const auto source_view =
        view<const Real>(sources.data(), options.particles, base.source_shape());
    libewald::VerletNeighborList<Real, Executor> neighbors;
    neighbors.rebuild(
        cell, position_view.template as<3>(), Real(real_cutoff), Real(skin), executor);
    executor.synchronize();
    const libewald::EvaluationNeighbors neighbor_view{neighbors.view()};
    auto                                evaluate = [&](auto& evaluation)
    { evaluation.evaluate(position_view, source_view, neighbor_view, executor); };
    Timing            gradient_time{}, independent_time{};
    std::vector<Real> potential_result, gradient_result, hessian_result;
    {
        PreparedEvaluation potential(options, cell, FieldKernel(base), executor, backend);
        PreparedEvaluation gradient_evaluation(
            options, cell, FieldKernel(gradient), executor, backend);
        PreparedEvaluation hessian_evaluation(
            options, cell, FieldKernel(hessian), executor, backend);
        gradient_time = measure(options, executor, [&] { evaluate(gradient_evaluation); });
        // One sample includes all three evaluations and one final synchronization.
        independent_time = measure(options,
                                   executor,
                                   [&]
                                   {
                                       evaluate(potential);
                                       evaluate(gradient_evaluation);
                                       evaluate(hessian_evaluation);
                                   });
        potential.result.download(executor);
        gradient_evaluation.result.download(executor);
        hessian_evaluation.result.download(executor);
        potential_result = std::move(potential.result.host);
        gradient_result  = std::move(gradient_evaluation.result.host);
        hessian_result   = std::move(hessian_evaluation.result.host);
    }
    PreparedEvaluation bundled(options, cell, FieldKernel(bundle), executor, backend);
    const auto         bundle_time = measure(options, executor, [&] { evaluate(bundled); });
    bundled.result.download(executor);
    // Compare each unique Hessian entry, allowing Cartesian's redundant xy/yx storage.
    double                               squared_error = 0, squared_reference = 0;
    constexpr std::array<std::size_t, 6> cartesian_hessian{0, 1, 2, 4, 5, 8};
    for (std::size_t particle = 0; particle < options.particles; ++particle)
        for (std::size_t component = 0; component < 10; ++component)
        {
            const double reference =
                component == 0  ? potential_result[particle]
                : component < 4 ? gradient_result[particle * 3 + component - 1]
                                : hessian_result[particle * decltype(hessian)::result_type::size +
                                                 (RepresentationValue == Representation::cartesian
                                                      ? cartesian_hessian[component - 4]
                                                      : component - 4)];
            const double value = bundled.result.host[particle * 10 + component];
            if (!std::isfinite(reference) || !std::isfinite(value))
                throw std::runtime_error("Nonfinite derivative benchmark output");
            squared_error += (value - reference) * (value - reference);
            squared_reference += reference * reference;
        }
    const double error     = std::sqrt(squared_error / std::max(squared_reference, 1e-300));
    const double tolerance = std::is_same_v<Real, float> ? 5e-3 : 1e-9;
    if (error > tolerance && !options.accuracy)
        throw std::runtime_error("Bundle/independent mismatch: " + std::to_string(error));
    constexpr bool cpu          = std::is_same_v<Executor, libewald::OpenMPExecutor>;
    const char*    backend_name = cpu ? "cpu" : "gpu";
    const char*    precision    = std::is_same_v<Real, double> ? "float64" : "float32";
    write_row(csv,
              options,
              Rank,
              RepresentationValue,
              backend_name,
              precision,
              "gradient",
              Base::source_type::size,
              gradient_time,
              error,
              1);
    write_row(csv,
              options,
              Rank,
              RepresentationValue,
              backend_name,
              precision,
              "independent_0_2",
              Base::source_type::size,
              independent_time,
              error,
              1);
    write_row(csv,
              options,
              Rank,
              RepresentationValue,
              backend_name,
              precision,
              "bundle_0_2",
              Base::source_type::size,
              bundle_time,
              error,
              independent_time.median / bundle_time.median);
    Results results;
    results.mesh.assign(bundled.result.host.begin(), bundled.result.host.end());
    // Small accuracy runs also use direct Ewald with identical cutoffs. This
    // isolates mesh approximation; it is not an infinite-cutoff reference.
    if constexpr (std::is_same_v<Real, double>)
    {
        if (options.accuracy)
        {
            libewald::PreparedPlan direct_plan(
                cell,
                libewald::EwaldCutoffs<Real>{Real(real_cutoff), Real(reciprocal_cutoff)},
                std::vector<FieldKernel>{FieldKernel(bundle)},
                executor);
            auto workspace = direct_plan.make_workspace(executor);
            direct_plan.evaluate_into(
                position_view, source_view, bundled.outputs, workspace, neighbor_view, executor);
            executor.synchronize();
            bundled.result.download(executor);
            results.direct.assign(bundled.result.host.begin(), bundled.result.host.end());
        }
    }
    return results;
}

template <std::size_t Rank, Representation RepresentationValue>
void run_representation(const Options& options, const MultipoleData<Rank>& data, std::ostream& csv)
{
    Results cpu_results, gpu_results;
    if (options.backend != "gpu")
        cpu_results = run_case<Rank, RepresentationValue, double>(
            options,
            data,
            libewald::OpenMPExecutor{options.threads},
            libewald::FftwBackend<double>{options.threads},
            csv);
#ifdef PME_SCALING_CUDA
    if (options.backend != "cpu")
        gpu_results = run_case<Rank, RepresentationValue, float>(
            options, data, libewald::CudaExecutor{0}, libewald::CufftBackend<float>{}, csv);
#endif
    if (!cpu_results.mesh.empty() && !gpu_results.mesh.empty())
        write_accuracy(options,
                       Rank,
                       RepresentationValue,
                       "gpu_float_vs_cpu_double_pme",
                       gpu_results.mesh,
                       cpu_results.mesh);
    if (options.accuracy)
    {
        const auto float_results = run_case<Rank, RepresentationValue, float>(
            options,
            data,
            libewald::OpenMPExecutor{options.threads},
            libewald::FftwBackend<float>{options.threads},
            csv);
        write_accuracy(options,
                       Rank,
                       RepresentationValue,
                       "cpu_float_vs_cpu_double_pme",
                       float_results.mesh,
                       cpu_results.mesh);
        write_accuracy(options,
                       Rank,
                       RepresentationValue,
                       "cpu_double_pme_vs_cpu_double_direct",
                       cpu_results.mesh,
                       cpu_results.direct);
        if (!gpu_results.mesh.empty())
        {
            write_accuracy(options,
                           Rank,
                           RepresentationValue,
                           "gpu_float_vs_cpu_float_pme",
                           gpu_results.mesh,
                           float_results.mesh);
            write_accuracy(options,
                           Rank,
                           RepresentationValue,
                           "gpu_float_vs_cpu_double_direct",
                           gpu_results.mesh,
                           cpu_results.direct);
        }
    }
}
template <std::size_t Rank>
void run_rank(const Options& options, std::ostream& csv)
{
    const auto data = make_data<Rank>(options.particles, options.length);
    run_representation<Rank, Representation::cartesian>(options, data, csv);
    run_representation<Rank, Representation::symmetric>(options, data, csv);
    run_representation<Rank, Representation::tesseral>(options, data, csv);
}
}  // namespace pme_scaling
