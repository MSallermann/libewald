// Complete double-precision PME, including real-space neighbor-list lifecycle costs.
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
using Clock = std::chrono::steady_clock;
volatile double complete_checksum;

template <class Function>
double elapsed_ms(Function&& function)
{
    const auto start = Clock::now();
    function();
    std::atomic_signal_fence(std::memory_order_seq_cst);
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int main(int argc, char** argv)
{
    const std::size_t threads = argc > 1 ? std::stoul(argv[1]) : 4;
    const std::size_t count   = argc > 2 ? std::stoul(argv[2]) : 4096;
    const double      cutoff  = argc > 3 ? std::stod(argv[3]) : .25;
    const std::string layout  = argc > 4 ? argv[4] : "complex";
    if (layout != "complex" && layout != "real")
        throw std::invalid_argument("transform must be complex or real");
    if (count == 0) throw std::invalid_argument("source count must be positive");
    const auto transform = layout == "real" ? FftTransform::real : FftTransform::complex;
    using Kernel         = SpatialDerivativeBundle<SimdSymmetricMultipoleKernel<5, 0, double>, 2>;
    using Interpolation  = SimdBSplineMeshInterpolation<4, double>;
    const Kernel         kernel(SimdSymmetricMultipoleKernel<5, 0, double>(.7));
    Tensor<double, 3, 3> lattice;
    lattice(0, 0) = lattice(1, 1) = lattice(2, 2) = 16;
    lattice(0, 1)                                 = .7;
    const PeriodicCell                                        cell(lattice);
    const OpenMPExecutor                                      executor(threads);
    TensorField<double, 3>                                    positions(count);
    libewald::detail::field_for_tensor_t<Kernel::source_type> sources(count);
    libewald::detail::field_for_tensor_t<Kernel::result_type> result(count), reference(count);
    std::mt19937                                              generator(37);
    std::uniform_real_distribution<double>                    uniform(-1, 1);
    for (std::size_t i = 0; i < count; ++i)
    {
        for (std::size_t a = 0; a < 3; ++a) positions(i, a) = 8 * (1 + uniform(generator));
        for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
            sources[i].data()[c] = uniform(generator);
    }
    const std::vector<FieldKernel<double, OpenMPExecutor, Interpolation>> kernels{kernel};
    PreparedPlan                   plan(cell,
                                        ParticleMeshParameters<double>{{32, 32, 32}, {cutoff, 2.5}},
                                        kernels,
                                        FftwBackend<double>(1, transform),
                                        Interpolation{},
                                        executor);
    auto                           workspace = plan.make_workspace(executor);
    Kernel::zero_mode_context_type context;
    context.volume = cell.volume();
    const std::array           outputs{FieldOutput<double>{result.view(), context}};
    const AllPairsNeighborList all_pairs(count);
    // Same exact cutoff in both paths; the skin only controls candidate storage/rebuilds.
    const double                               skin = .2;
    VerletNeighborList<double, OpenMPExecutor> verlet;
    const double                               build_ms =
        elapsed_ms([&] { verlet.rebuild(cell, positions.view(), cutoff, skin, executor); });
    const auto  translations = real_space_lattice_translations(cell, cutoff);
    std::size_t candidates = 0, accepted = 0;
    for (std::size_t i = 0; i < count; ++i)
    {
        candidates += verlet.neighbors(i).size();
        libewald::summation::visit_real_space_pairs(
            cell, cutoff, positions.view(), verlet, i, [&](auto, const auto&) { ++accepted; });
    }
    const auto consume = [&]
    {
        double sum = 0;
        for (std::size_t i = 0; i < count; ++i)
            for (std::size_t c = 0; c < Kernel::result_type::size; ++c) sum += result[i].data()[c];
        complete_checksum = sum;
    };
    const auto run = [&](int mode, EwaldStage stage)
    {
        const EvaluationNeighbors rows =
            mode == 0 ? EvaluationNeighbors(all_pairs) : EvaluationNeighbors(verlet.view());
        plan.evaluate_into(
            positions.view(), sources.view(), outputs, workspace, rows, executor, stage);
    };
    std::cout << std::setprecision(12)
              << "sources,threads,transform,cutoff,skin,neighbors,stage,sample,milliseconds,"
                 "candidate_images,accepted_images,normalized_error\n";
    const auto emit = [&](int mode, const char* stage, int sample, double ms, double error)
    {
        std::cout << count << ',' << threads << ',' << layout << ',' << cutoff << ',' << skin << ','
                  << (mode ? "verlet" : "all_pairs") << ',' << stage << ',' << sample << ',' << ms
                  << ',' << (mode ? candidates : count * count * translations.size()) << ','
                  << accepted << ',' << error << '\n';
    };
    emit(1, "neighbor_build", 0, build_ms, 0);
    for (int sample = 0; sample < 5; ++sample)
    {
        const double ms = elapsed_ms(
            [&]
            {
                if (verlet.needs_rebuild(cell, positions.view(), cutoff, executor))
                    throw std::runtime_error("Unmoved positions require neighbor rebuild");
            });
        emit(1, "neighbor_check", sample, ms, 0);
    }
    const std::array stages{
        EwaldStage::real_space, EwaldStage::reciprocal_space, EwaldStage::complete};
    const std::array names{"real_space", "reciprocal", "complete"};
    for (std::size_t part = 0; part < stages.size(); ++part)
    {
        run(0, stages[part]);
        reference = result;
        run(1, stages[part]);
        double error = 0, norm = 0;
        for (std::size_t i = 0; i < count; ++i)
            for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
            {
                const double a = reference[i].data()[c], b = result[i].data()[c];
                if (!std::isfinite(a) || !std::isfinite(b) ||
                    std::abs(a - b) > 2e-13 * std::max(1., std::abs(a)))
                    throw std::runtime_error("Neighbor providers disagree");
                error = std::max(error, std::abs(a - b));
                norm  = std::max(norm, std::abs(a));
            }
        error /= std::max(norm, 1e-30);
        for (int sample = 0; sample < 5; ++sample)
            for (int turn = 0; turn < 2; ++turn)
            {
                const int    mode = (sample + turn) % 2;
                const double ms   = elapsed_ms([&] { run(mode, stages[part]); });
                consume();
                emit(mode, names[part], sample, ms, error);
            }
    }
}
