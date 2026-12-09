#include <catch2/catch_approx.hpp>
#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/backends/cufft.hpp>
#include <libewald/evaluation.hpp>
#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
#endif
#include <atomic>
#include <chrono>
#include <iostream>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/particle_mesh.hpp>
#include <libewald/strain.hpp>
#include <thread>

#include "../common/coupled_yukawa_cuda.hpp"

namespace
{
struct Stream
{
    cudaStream_t value{};
    Stream()
    {
        libewald::detail::check_cuda(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking));
    }
    ~Stream() { cudaStreamDestroy(value); }
};

template <class Real>
void fft_round_trip()
{
    using namespace libewald;
    Stream                   stream;
    const CudaExecutor       executor(0, stream.value);
    const CufftBackend<Real> backend;
    const GridShape          shape{3, 4, 5};
    const auto               forward = backend.make_plan(shape, 2, FftDirection::forward, executor);
    const auto            backward = backend.make_plan(shape, 2, FftDirection::backward, executor);
    auto                  buffer   = backend.make_buffer(120, executor);
    CudaBuffer<std::byte> scratch(std::max(forward.workspace_size(), backward.workspace_size()),
                                  executor);
    CudaHostBuffer<Real>  host(240);
    for (std::size_t i = 0; i < host.size(); ++i) host.data()[i] = Real(i % 11) / Real{8};
    buffer.storage().upload_async({host.data(), host.size()}, executor);
    forward.execute(buffer, {scratch.data(), scratch.size()}, executor);
    backward.execute(buffer, {scratch.data(), scratch.size()}, executor);
    buffer.storage().download_async({host.data(), host.size()}, executor);
    executor.synchronize();
    for (std::size_t i = 0; i < host.size(); ++i)
        CHECK(host.data()[i] / Real{60} == Catch::Approx(Real(i % 11) / Real{8})
                                               .margin(std::same_as<Real, float> ? 2.e-6 : 1.e-12));
    auto wrong = backend.make_buffer(119, executor);
    CHECK_THROWS_AS(forward.execute(wrong, {scratch.data(), scratch.size()}, executor),
                    std::invalid_argument);
    if (forward.workspace_size() != 0)
        CHECK_THROWS_AS(forward.execute(buffer, {}, executor), std::invalid_argument);
}

template <class Real>
void coupled_fields()
{
    using namespace libewald;
    constexpr auto convention = MultipoleKernelConvention::physical_field;
    using Kernel              = CartesianMultipoleKernel<1, 0, convention, Real>;
    using Gradient            = CartesianMultipoleKernel<1, 1, convention, Real>;
    const Kernel                 kernel(Real{0.75});
    const Gradient               gradient(Real{0.75});
    const StrainDerivativeKernel strain(kernel);
    Stream                       stream;
    const CudaExecutor           executor(0, stream.value);
    const OpenMPExecutor         cpu(2);
    Tensor<Real, 3, 3>           lattice;
    lattice(0, 0) = Real{6};
    lattice(1, 1) = Real{5.5};
    lattice(2, 2) = Real{6.4};
    lattice(0, 1) = Real{0.4};
    lattice(1, 2) = Real{-0.3};
    PeriodicCell                            cell(lattice);
    const ParticleMeshParameters<Real>      parameters{{24, 26, 28}, Real{4.2}, Real{5.2}};
    const BSplineMeshInterpolation<4, Real> interpolation;
    // Prepare on another stream; execution must use the explicitly supplied stream.
    std::vector<libewald::FieldKernel<Real,
                                      libewald::CudaExecutor,
                                      std::remove_cvref_t<decltype(interpolation)>>>
                           plan_kernels{kernel, gradient, strain};
    libewald::PreparedPlan plan(
        cell, parameters, plan_kernels, CufftBackend<Real>{}, interpolation, CudaExecutor{0});
    auto                           workspace = plan.make_workspace(executor);
    CudaHostBuffer<Real>           hp(12), hs(12), hy(12), hg(36), he(108);
    TensorFieldView<Real, 3>       p(hp.data(), 4), s(hs.data(), 4), y(hy.data(), 4);
    TensorFieldView<Real, 3, 3>    g(hg.data(), 4);
    TensorFieldView<Real, 3, 3, 3> e(he.data(), 4);
    for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t a = 0; a < 3; ++a)
        {
            p(i, a) = Real{0.3} + Real{0.7} * Real(i) + Real{0.2} * Real(a * i);
            s(i, a) = Real{0.1} * Real(1 + i + a);
        }
    CudaBuffer<Real> dp(12, executor), ds(12, executor), dy(12, executor), dg(36, executor),
        de(108, executor);
    const TensorFieldView<const Real, 3> pv(dp.data(), 4), sv(ds.data(), 4);
    const TensorFieldView<Real, 3>       yv(dy.data(), 4);
    const TensorFieldView<Real, 3, 3>    gv(dg.data(), 4);
    const TensorFieldView<Real, 3, 3, 3> ev(de.data(), 4);
    ds.upload_async({hs.data(), hs.size()}, executor);
    VerletNeighborList<Real, CudaExecutor>  neighbors;
    typename Kernel::zero_mode_context_type context;
    context.external_permittivity = Real{1};
    for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t a = 0; a < 3; ++a) context.total_dipole(a) += s(i, a);
    for (int step = 0; step < 2; ++step)
    {
        lattice(0, 0) += Real{0.2};
        cell           = PeriodicCell(lattice);
        context.volume = cell.volume();
        plan.update_cell(cell, executor);
        workspace = plan.make_workspace(executor);
        dp.upload_async({hp.data(), hp.size()}, executor);
        neighbors.rebuild(cell, pv, parameters.real_space_cutoff, Real{0.4}, executor);
        plan.evaluate_into(pv,
                           sv,
                           std::array{libewald::FieldOutput<Real>{yv, context},
                                      libewald::FieldOutput<Real>{gv, context},
                                      libewald::FieldOutput<Real>{ev, context}},
                           workspace,
                           neighbors.view(),
                           executor);
        // Repeated evaluation must overwrite, without rebuilding or resizing.
        plan.evaluate_into(pv,
                           sv,
                           std::array{libewald::FieldOutput<Real>{yv, context},
                                      libewald::FieldOutput<Real>{gv, context},
                                      libewald::FieldOutput<Real>{ev, context}},
                           workspace,
                           neighbors.view(),
                           executor);
        dy.download_async({hy.data(), hy.size()}, executor);
        dg.download_async({hg.data(), hg.size()}, executor);
        de.download_async({he.data(), he.size()}, executor);
        executor.synchronize();
#ifdef LIBEWALD_HAS_FFTW
        std::vector<libewald::FieldKernel<Real,
                                          libewald::OpenMPExecutor,
                                          std::remove_cvref_t<decltype(interpolation)>>>
                               reference_plan_kernels{kernel, gradient, strain};
        libewald::PreparedPlan reference_plan(
            cell, parameters, reference_plan_kernels, FftwBackend<Real>{2}, interpolation, cpu);
        auto                       reference_workspace = reference_plan.make_workspace(cpu);
        TensorField<Real, 3>       ry(4);
        TensorField<Real, 3, 3>    rg(4);
        TensorField<Real, 3, 3, 3> re(4);
        reference_plan.evaluate_into(p,
                                     s,
                                     std::array{libewald::FieldOutput<Real>{ry.view(), context},
                                                libewald::FieldOutput<Real>{rg.view(), context},
                                                libewald::FieldOutput<Real>{re.view(), context}},
                                     reference_workspace,
                                     AllPairsNeighborList(4),
                                     cpu);
        const double tolerance = (std::same_as<Real, float>) ? 8.e-5 : 2.e-11;
        auto         compare   = [&](auto actual, auto expected)
        {
            using View = decltype(actual);
            for (std::size_t i = 0; i < 4; ++i)
                for (std::size_t c = 0; c < View::tensor_size; ++c)
                    CHECK(
                        actual[i].data()[c] ==
                        Catch::Approx(expected[i].data()[c]).margin(tolerance).epsilon(tolerance));
        };
        compare(y, ry.view());
        compare(g, rg.view());
        compare(e, re.view());
#endif
        // The direct sum is independent of interpolation and FFT adapters.
        EwaldPlan direct_plan(
            cell,
            kernel,
            EwaldCutoffs<Real>{parameters.real_space_cutoff, parameters.reciprocal_space_cutoff},
            cpu);
        EwaldWorkspace<Kernel> direct_workspace(direct_plan.reciprocal_vectors().size(), cpu);
        TensorField<Real, 3>   direct(4);
        evaluate_into(direct_plan,
                      p,
                      s,
                      direct.view(),
                      context,
                      direct_workspace,
                      AllPairsNeighborList(4),
                      cpu);
        for (std::size_t i = 0; i < 4; ++i)
            for (std::size_t a = 0; a < 3; ++a)
                CHECK(y(i, a) == Catch::Approx(direct(i, a)).margin(3.e-4));
    }
}
template <class Real,
          std::size_t Order,
          class Interpolation = libewald::BSplineMeshInterpolation<Order, Real>>
void custom_field()
{
    using namespace libewald;
    using Kernel = test_support::CoupledYukawa<Real>;
    const Kernel         kernel;
    const CudaExecutor   executor(0);
    const OpenMPExecutor cpu(2);
    Tensor<Real, 3, 3>   lattice;
    for (std::size_t a = 0; a < 3; ++a) lattice(a, a) = Real{5};
    lattice(0, 1) = Real{0.6};
    const PeriodicCell                 cell(lattice);
    const ParticleMeshParameters<Real> parameters{{24, 24, 24}, Real{4.2}, Real{4.5}};
    const Interpolation                interpolation;
    ParticleMeshPlan plan(cell, kernel, parameters, CufftBackend<Real>{}, interpolation, executor);
    ParticleMeshWorkspace workspace(plan, executor);
    for (const std::size_t count : {0, 5})
    {
        CAPTURE(Order, count);
        CudaHostBuffer<Real> hp(count * 3), hs(count * 2), hy(count * 2 + 2);
        CudaBuffer<Real> dp(hp.size(), executor), ds(hs.size(), executor), dy(hy.size(), executor);
        // Negative particle strides and component-major storage on both sides.
        const auto               first  = count == 0 ? 0 : count - 1;
        const std::ptrdiff_t     stride = static_cast<std::ptrdiff_t>(count);
        TensorFieldView<Real, 3> p(count ? hp.data() + first : hp.data(), count, {-1, stride});
        TensorFieldView<Real, 2> s(count ? hs.data() + first : hs.data(), count, {-1, stride});
        TensorFieldView<Real, 2> y(hy.data() + 1 + first, count, {-1, stride});
        TensorFieldView<const Real, 3> pv(
            count ? dp.data() + first : dp.data(), count, {-1, stride});
        TensorFieldView<const Real, 2> sv(
            count ? ds.data() + first : ds.data(), count, {-1, stride});
        TensorFieldView<Real, 2>                yv(dy.data() + 1 + first, count, {-1, stride});
        typename Kernel::zero_mode_context_type context{};
        context.volume = cell.volume();
        for (std::size_t i = 0; i < count; ++i)
        {
            for (std::size_t a = 0; a < 3; ++a)
                p(i, a) = Real{-0.4} + Real{0.6} * Real(i) + Real{0.13} * Real(a * i);
            for (std::size_t a = 0; a < 2; ++a)
            {
                s(i, a) = Real{0.1} * Real(i + a + 1);
                context.total(a) += s(i, a);
            }
        }
        std::fill_n(hy.data(), hy.size(), Real{-99});
        dp.upload_async({hp.data(), hp.size()}, executor);
        ds.upload_async({hs.data(), hs.size()}, executor);
        dy.upload_async({hy.data(), hy.size()}, executor);
        const AllPairsNeighborList neighbors(count);
        if (count)
        {
            const TensorFieldView<Real, 2> wrong(yv.data(), count - 1, yv.strides());
            CHECK_THROWS_AS(
                evaluate_into(plan, pv, sv, wrong, context, workspace, neighbors, executor),
                std::invalid_argument);
            CHECK_THROWS_AS(evaluate_into(plan,
                                          pv,
                                          sv,
                                          yv,
                                          context,
                                          workspace,
                                          AllPairsNeighborList(count - 1),
                                          executor),
                            std::invalid_argument);
            auto other_parameters = parameters;
            other_parameters.grid.x += 2;
            ParticleMeshPlan other_plan(
                cell, kernel, other_parameters, CufftBackend<Real>{}, interpolation, executor);
            ParticleMeshWorkspace other_workspace(other_plan, executor);
            CHECK_THROWS_AS(
                evaluate_into(plan, pv, sv, yv, context, other_workspace, neighbors, executor),
                std::invalid_argument);
            dy.download_async({hy.data(), hy.size()}, executor);
            executor.synchronize();
            for (std::size_t i = 0; i < hy.size(); ++i) CHECK(hy.data()[i] == Real{-99});
        }
        evaluate_into(plan, pv, sv, yv, context, workspace, neighbors, executor);
        evaluate_into(plan, pv, sv, yv, context, workspace, neighbors, executor);
        dy.download_async({hy.data(), hy.size()}, executor);
        executor.synchronize();
        CHECK(hy.data()[0] == Real{-99});
        CHECK(hy.data()[hy.size() - 1] == Real{-99});
#ifdef LIBEWALD_HAS_FFTW
        ParticleMeshPlan reference_plan(
            cell, kernel, parameters, FftwBackend<Real>{2}, interpolation, cpu);
        ParticleMeshWorkspace reference_workspace(reference_plan, cpu);
        TensorField<Real, 2>  reference(count);
        evaluate_into(
            reference_plan, p, s, reference.view(), context, reference_workspace, neighbors, cpu);
        const double tolerance = (std::same_as<Real, float>) ? 3.e-4 : 3.e-11;
        for (std::size_t i = 0; i < count; ++i)
            for (std::size_t a = 0; a < 2; ++a)
                CHECK(y(i, a) ==
                      Catch::Approx(reference(i, a)).epsilon(tolerance).margin(tolerance));
#endif
        if constexpr (Order == 6)
        {
            EwaldPlan direct_plan(cell,
                                  kernel,
                                  EwaldCutoffs<Real>{parameters.real_space_cutoff,
                                                     parameters.reciprocal_space_cutoff},
                                  cpu);
            EwaldWorkspace<Kernel> direct_workspace(direct_plan.reciprocal_vectors().size(), cpu);
            TensorField<Real, 2>   reference(count);
            evaluate_into(
                direct_plan, p, s, reference.view(), context, direct_workspace, neighbors, cpu);
            for (std::size_t i = 0; i < count; ++i)
                for (std::size_t a = 0; a < 2; ++a)
                    CHECK(y(i, a) == Catch::Approx(reference(i, a)).margin(5.e-4));
        }
    }
}

}  // namespace
TEST_CASE("cuFFT complex batches round trip in both precisions", "[cuda][fft]")
{
    fft_round_trip<float>();
    fft_round_trip<double>();
}
TEST_CASE("CUDA PME shares FFTs for fields and spatial and cell derivatives", "[cuda][pme]")
{
    coupled_fields<float>();
    coupled_fields<double>();
}
TEST_CASE("CUDA PME accepts custom complex operators, spline orders and strided fields",
          "[cuda][pme]")
{
    custom_field<float, 2>();
    custom_field<double, 2>();
    custom_field<double, 2, libewald::TrilinearMeshInterpolation<double>>();
    custom_field<float, 6>();
    custom_field<double, 6>();
}
TEST_CASE("cuFFT rebinds streams and work areas without waiting", "[cuda][fft]")
{
    using namespace libewald;
    Stream                     first_stream, second_stream;
    const CudaExecutor         first(0, first_stream.value), second(0, second_stream.value);
    const CufftBackend<double> backend;
    const GridShape            shape{17, 19, 23};
    const auto                 points = shape.point_count();
    const auto                 plan   = backend.make_plan(shape, 1, FftDirection::forward, first);
    REQUIRE(plan.workspace_size() > 0);
    auto a = backend.make_buffer(points, first), b = backend.make_buffer(points, second);
    CudaBuffer<std::byte>  sa(plan.workspace_size(), first), sb(plan.workspace_size(), second);
    CudaHostBuffer<double> ha(2 * points), hb(2 * points);
    ha.data()[0] = 1;
    hb.data()[0] = 2;
    a.storage().upload_async({ha.data(), ha.size()}, first);
    b.storage().upload_async({hb.data(), hb.size()}, second);
    struct Gate
    {
        std::atomic<bool> release{false};
        bool              timed_out = false;
        ~Gate() { release = true; }
    } gate;
    detail::check_cuda(cudaLaunchHostFunc(
        first.stream(),
        [](void* data)
        {
            auto&      gate     = *static_cast<Gate*>(data);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!gate.release.load())
            {
                if (std::chrono::steady_clock::now() >= deadline)
                {
                    gate.timed_out = true;
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        },
        &gate));
    // The first execution cannot start yet. Rebinding the same handle for a
    // second stream must neither wait for it nor steal its private work area.
    plan.execute(a, {sa.data(), sa.size()}, first);
    plan.execute(b, {sb.data(), sb.size()}, second);
    b.storage().download_async({hb.data(), hb.size()}, second);
    second.synchronize();
    gate.release = true;
    a.storage().download_async({ha.data(), ha.size()}, first);
    first.synchronize();
    CHECK_FALSE(gate.timed_out);
    for (std::size_t i = 0; i < points; ++i)
    {
        CHECK(ha.data()[2 * i] == Catch::Approx(1.0));
        CHECK(hb.data()[2 * i] == Catch::Approx(2.0));
        CHECK(ha.data()[2 * i + 1] == Catch::Approx(0.0).margin(1.e-12));
        CHECK(hb.data()[2 * i + 1] == Catch::Approx(0.0).margin(1.e-12));
    }
}
int main(int argc, char** argv)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
    {
        std::cout << "No usable CUDA device\n";
        return 77;
    }
    return Catch::Session().run(argc, argv);
}
