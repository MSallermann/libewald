// Compare interpolation policies inside otherwise identical rank-five bundle PME plans.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/mesh/simd/interpolation.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/simd/multipole.hpp>
#include <random>
#include <string>
using namespace libewald;
using Clock = std::chrono::steady_clock;
volatile double checksum;
template <class F>
double timed(F&& f, size_t source_count)
{
    auto start = Clock::now();
    for (size_t i = 0; i < source_count; ++i)
    {
        f();
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    return std::chrono::duration<double>(Clock::now() - start).count();
}
template <class Real>
void measure(size_t source_count, int threads, FftTransform transform)
{
    using Kernel    = SpatialDerivativeBundle<SimdSymmetricMultipoleKernel<5, 0, Real>, 2>;
    using Ordinary  = BSplineMeshInterpolation<4, Real>;
    using Stencil   = SimdBSplineMeshInterpolation<4, Real, MeshSimdAxis::stencil>;
    using Particles = SimdBSplineMeshInterpolation<4, Real, MeshSimdAxis::particles>;
    const Kernel       kernel(SimdSymmetricMultipoleKernel<5, 0, Real>(Real(.7)));
    Tensor<Real, 3, 3> lattice;
    lattice(0, 0) = lattice(1, 1) = lattice(2, 2) = Real(16);
    lattice(0, 1)                                 = Real(.7);
    PeriodicCell<Real>                                                 cell(lattice);
    OpenMPExecutor                                                     executor(threads);
    TensorField<Real, 3>                                               positions(source_count);
    libewald::detail::field_for_tensor_t<typename Kernel::source_type> sources(source_count);
    libewald::detail::field_for_tensor_t<typename Kernel::result_type> scalar_result(source_count),
        stencil_result(source_count), particle_result(source_count);
    std::mt19937                         generator(37);
    std::uniform_real_distribution<Real> uniform(Real(-1), Real(1));
    for (size_t i = 0; i < source_count; ++i)
    {
        for (size_t j = 0; j < 3; ++j) positions(i, j) = Real(8) * (Real(1) + uniform(generator));
        for (size_t j = 0; j < Kernel::source_type::size; ++j)
            sources[i].data()[j] = uniform(generator);
    }
    // Prepare and allocate once; only evaluation is timed.
    auto make_plan = [&]<class I>(I interpolation)
    {
        std::vector<FieldKernel<Real, OpenMPExecutor, I>> kernels{kernel};
        return PreparedPlan<Real, OpenMPExecutor, FftwBackend<Real>, I>(
            cell,
            ParticleMeshParameters<Real>{{32, 32, 32}, {Real(.25), Real(2.5)}},
            kernels,
            FftwBackend<Real>(1, transform),
            interpolation,
            executor);
    };
    auto scalar_plan        = make_plan(Ordinary{});
    auto stencil_plan       = make_plan(Stencil{});
    auto particle_plan      = make_plan(Particles{});
    auto scalar_workspace   = scalar_plan.make_workspace(executor);
    auto stencil_workspace  = stencil_plan.make_workspace(executor);
    auto particle_workspace = particle_plan.make_workspace(executor);
    typename Kernel::zero_mode_context_type context;
    context.volume = cell.volume();
    std::array scalar_outputs{FieldOutput<Real>{scalar_result.view(), context}},
        stencil_outputs{FieldOutput<Real>{stencil_result.view(), context}},
        particle_outputs{FieldOutput<Real>{particle_result.view(), context}};
    AllPairsNeighborList rows(source_count);
    auto run = [&](int variant, EwaldStage stage, WriteMode write = WriteMode::overwrite)
    {
        if (variant == 0)
            scalar_plan.evaluate_into(positions.view(),
                                      sources.view(),
                                      scalar_outputs,
                                      scalar_workspace,
                                      rows,
                                      executor,
                                      stage,
                                      write);
        if (variant == 1)
            stencil_plan.evaluate_into(positions.view(),
                                       sources.view(),
                                       stencil_outputs,
                                       stencil_workspace,
                                       rows,
                                       executor,
                                       stage,
                                       write);
        if (variant == 2)
            particle_plan.evaluate_into(positions.view(),
                                        sources.view(),
                                        particle_outputs,
                                        particle_workspace,
                                        rows,
                                        executor,
                                        stage,
                                        write);
    };
    auto error = [&](Real scale = Real(1))
    {
        double max_error = 0, max_reference = 0;
        for (size_t i = 0; i < source_count; ++i)
            for (size_t j = 0; j < Kernel::result_type::size; ++j)
            {
                double expected = scale * scalar_result[i].data()[j];
                max_error = std::max({max_error,
                                      std::abs(double(stencil_result[i].data()[j]) - expected),
                                      std::abs(double(particle_result[i].data()[j]) - expected)});
                max_reference = std::max(max_reference, std::abs(expected));
            }
        max_error /= std::max(max_reference, 1e-30);
        if (!std::isfinite(max_error) || max_error > (sizeof(Real) == 4 ? 2e-5 : 2e-13))
            throw std::runtime_error("PME accuracy");
        return max_error;
    };
    for (auto stage : {EwaldStage::reciprocal_space, EwaldStage::complete})
    {
        for (int variant = 0; variant < 3; ++variant) run(variant, stage);
        double max_error = error();
        run(1, stage, WriteMode::add);
        run(2, stage, WriteMode::add);
        error(Real(2));
        // Calibrate each variant independently and rotate the sample order.
        size_t repetitions[3];
        for (int variant = 0; variant < 3; ++variant)
        {
            repetitions[variant] = 1;
            while (timed([&] { run(variant, stage); }, repetitions[variant]) < .01)
                repetitions[variant] *= 2;
        }
        std::array<std::array<double, 5>, 3> timings;
        for (int sample = 0; sample < 5; ++sample)
            for (int j = 0; j < 3; ++j)
            {
                int variant = (sample + j) % 3;
                timings[variant][sample] =
                    timed([&] { run(variant, stage); }, repetitions[variant]) /
                    repetitions[variant];
            }
        double sum = 0;
        for (size_t i = 0; i < source_count; ++i)
            for (size_t j = 0; j < Kernel::result_type::size; ++j)
                sum += scalar_result[i].data()[j] + stencil_result[i].data()[j] +
                       particle_result[i].data()[j];
        checksum = sum;
        const char* names[]{"scalar", "stencil", "particles"};
        for (int variant = 0; variant < 3; ++variant)
        {
            std::sort(timings[variant].begin(), timings[variant].end());
            std::cout << (sizeof(Real) == 4 ? "float" : "double") << ',' << source_count << ','
                      << threads << ',' << (transform == FftTransform::real ? "real" : "complex")
                      << ',' << (stage == EwaldStage::complete ? "complete" : "reciprocal") << ','
                      << names[variant] << ',' << timings[variant][2] * 1e3 << ',' << max_error
                      << std::endl;
        }
    }
}
int main(int argc, char** argv)
{
    std::cout
        << std::setprecision(10)
        << "precision,sources,threads,transform,stage,variant,milliseconds,normalized_error\n";
    const int         threads = argc > 1 ? std::stoi(argv[1]) : 1;
    const std::string mode    = argc > 2 ? argv[2] : "complex";
    if (mode != "complex" && mode != "real")
        throw std::invalid_argument("transform must be complex or real");
    const auto        transform      = mode == "real" ? FftTransform::real : FftTransform::complex;
    const size_t      selected_count = argc > 3 ? std::stoul(argv[3]) : 0;
    const std::string precision      = argc > 4 ? argv[4] : "both";
    if (precision != "both" && precision != "float" && precision != "double")
        throw std::invalid_argument("precision must be float, double, or both");
    const auto run = [&](size_t count)
    {
        if (precision != "double") measure<float>(count, threads, transform);
        if (precision != "float") measure<double>(count, threads, transform);
    };
    if (selected_count)
        run(selected_count);
    else
        for (size_t count : {256, 1024, 4096}) run(count);
}
