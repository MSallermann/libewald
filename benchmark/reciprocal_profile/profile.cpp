// Profile the actual PreparedPlan pipeline through an instrumented include overlay.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/mesh/simd/interpolation.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/simd/multipole.hpp>
#include <optional>
#include <random>
#include <stdexcept>

#include "phase_timer.hpp"

using namespace libewald;
volatile double checksum;

// A control: one plan, one workspace, identical assignment/FFT/map code and
// allocations. Only the gather implementation is switched between evaluations.
template <class Real>
struct SwitchableInterpolation : BSplineMeshInterpolation<4, Real>
{
    const bool* simd;
    explicit SwitchableInterpolation(const bool* selected) : simd(selected) {}
    std::size_t preferred_gather_batch_size() const noexcept { return 32; }
    template <bool Add, class Positions, class Mesh, class Results>
    void gather_batch(const PeriodicCell<Real>& cell,
                      GridShape                 shape,
                      const Positions&          positions,
                      const Mesh&               mesh,
                      Results&                  results,
                      std::size_t               first,
                      std::size_t               count) const
    {
        if (*simd)
            SimdBSplineMeshInterpolation<4, Real>{}.template gather_batch<Add>(
                cell, shape, positions, mesh, results, first, count);
        else
            for (std::size_t i = first; i < first + count; ++i)
                libewald::mesh::gather_particle<Add>(BSplineMeshInterpolation<4, Real>{},
                                                     cell,
                                                     shape,
                                                     shape.point_count(),
                                                     positions[i],
                                                     mesh,
                                                     results[i]);
    }
};

template <class Real>
void profile(std::size_t count, int threads, int trials, bool shared)
{
    using Kernel   = SpatialDerivativeBundle<SimdSymmetricMultipoleKernel<5, 0, Real>, 2>;
    using Ordinary = BSplineMeshInterpolation<4, Real>;
    using Simd     = SimdBSplineMeshInterpolation<4, Real>;
    using Switch   = SwitchableInterpolation<Real>;
    const Kernel       kernel(SimdSymmetricMultipoleKernel<5, 0, Real>(Real(.7)));
    Tensor<Real, 3, 3> lattice;
    lattice(0, 0) = lattice(1, 1) = lattice(2, 2) = Real(16);
    lattice(0, 1)                                 = Real(.7);
    const PeriodicCell<Real>                                           cell(lattice);
    const OpenMPExecutor                                               executor(threads);
    TensorField<Real, 3>                                               positions(count);
    libewald::detail::field_for_tensor_t<typename Kernel::source_type> sources(count);
    libewald::detail::field_for_tensor_t<typename Kernel::result_type> result(count),
        reference(count);
    std::mt19937                         generator(37);
    std::uniform_real_distribution<Real> uniform(Real(-1), Real(1));
    for (std::size_t i = 0; i < count; ++i)
    {
        for (std::size_t a = 0; a < 3; ++a)
            positions(i, a) = Real(8) * (Real(1) + uniform(generator));
        for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
            sources[i].data()[c] = uniform(generator);
    }
    AllPairsNeighborList                    rows(count);
    typename Kernel::zero_mode_context_type context;
    context.volume = cell.volume();
    std::array outputs{FieldOutput<Real>{result.view(), context}};
    auto       make_plan = [&]<class Interpolation>(Interpolation interpolation)
    {
        std::vector<FieldKernel<Real, OpenMPExecutor, Interpolation>> kernels{kernel};
        return PreparedPlan<Real, OpenMPExecutor, FftwBackend<Real>, Interpolation>(
            cell,
            ParticleMeshParameters<Real>{{32, 32, 32}, {Real(.25), Real(2.5)}},
            kernels,
            FftwBackend<Real>(1),
            interpolation,
            executor);
    };
    const auto evaluate = [&](const auto& plan, auto& workspace)
    {
        plan.evaluate_into(positions.view(),
                           sources.view(),
                           outputs,
                           workspace,
                           rows,
                           executor,
                           EwaldStage::reciprocal_space);
    };
    auto collect = [&](auto&& run, int trial)
    {
        for (int warmup = 0; warmup < 4; ++warmup)
        {
            run(0);
            run(1);
        }
        run(0);
        reference = result;
        run(1);
        double error = 0, norm = 0;
        for (std::size_t i = 0; i < count; ++i)
            for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
            {
                const double a = reference[i].data()[c], b = result[i].data()[c];
                if (!std::isfinite(a) || !std::isfinite(b))
                    throw std::runtime_error("Nonfinite output");
                error = std::max(error, std::abs(a - b));
                norm  = std::max(norm, std::abs(a));
            }
        error /= std::max(norm, 1e-30);
        if (error > (sizeof(Real) == 4 ? 2e-5 : 2e-13)) throw std::runtime_error("Output mismatch");
        // Every sample alternates variants; equal repetitions prevent differing
        // cache histories caused by variant-specific calibration.
        constexpr int repetitions = 3;
        for (int sample = 0; sample < 12; ++sample)
        {
            for (int turn = 0; turn < 2; ++turn)
            {
                const int            variant = (sample + turn + trial) % 2;
                pme_profile::Timings times{};
                pme_profile::active = &times;
                const auto start    = pme_profile::Clock::now();
                for (int repeat = 0; repeat < repetitions; ++repeat)
                {
                    run(variant);
                    std::atomic_signal_fence(std::memory_order_seq_cst);
                }
                const double total =
                    std::chrono::duration<double>(pme_profile::Clock::now() - start).count();
                pme_profile::active = nullptr;
                double sum          = 0;
                for (std::size_t i = 0; i < count; ++i)
                    for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                        sum += result[i].data()[c];
                checksum = sum;
                const char* names[]{"assignment",
                                    "forward_fft",
                                    "modes",
                                    "inverse_fft",
                                    "interpolation",
                                    "other",
                                    "total"};
                double      accounted = 0;
                for (double value : times) accounted += value;
                for (std::size_t phase = 0; phase < 7; ++phase)
                {
                    const double time =
                        phase < 5 ? times[phase] : (phase == 5 ? total - accounted : total);
                    std::cout << (sizeof(Real) == 4 ? "float" : "double") << ',' << count << ','
                              << threads << ',' << (shared ? "shared" : "separate") << ',' << trial
                              << ',' << sample << ',' << (variant ? "stencil" : "scalar") << ','
                              << names[phase] << ',' << time * 1e3 / repetitions << ',' << error
                              << '\n';
                }
            }
            std::cout.flush();
        }
    };
    for (int trial = 0; trial < trials; ++trial)
    {
        if (shared)
        {
            bool use_simd = false;
            auto plan     = make_plan(Switch(&use_simd));
            auto work     = plan.make_workspace(executor);
            collect(
                [&](int variant)
                {
                    use_simd = variant;
                    evaluate(plan, work);
                },
                trial);
        }
        else
        {
            // Reverse plan creation order between trials.
            using ScalarPlan = decltype(make_plan(Ordinary{}));
            using SimdPlan   = decltype(make_plan(Simd{}));
            std::optional<ScalarPlan> scalar;
            std::optional<SimdPlan>   simd;
            if (trial % 2)
            {
                simd.emplace(make_plan(Simd{}));
                scalar.emplace(make_plan(Ordinary{}));
            }
            else
            {
                scalar.emplace(make_plan(Ordinary{}));
                simd.emplace(make_plan(Simd{}));
            }
            auto scalar_work = scalar->make_workspace(executor);
            auto simd_work   = simd->make_workspace(executor);
            collect(
                [&](int variant)
                {
                    if (variant)
                        evaluate(*simd, simd_work);
                    else
                        evaluate(*scalar, scalar_work);
                },
                trial);
        }
    }
}
int main(int argc, char** argv)
{
    const int         threads = argc > 1 ? std::stoi(argv[1]) : 1;
    const std::size_t count   = argc > 2 ? std::stoul(argv[2]) : 4096;
    const int         trials  = argc > 3 ? std::stoi(argv[3]) : 3;
    std::cout << std::setprecision(10)
              << "precision,sources,threads,experiment,trial,sample,variant,phase,milliseconds,"
                 "normalized_error\n";
    for (bool shared : {false, true})
    {
        profile<double>(count, threads, trials, shared);
        profile<float>(count, threads, trials, shared);
    }
}
