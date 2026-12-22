#include "../common/gpu_backend.hpp"
using namespace test_support;

#include <array>
#include <cmath>
#include <cstdio>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/multipole_reciprocal_strain.hpp>
#include <libewald/ewald/reciprocal_strain.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>

#include "../common/coupled_yukawa_cuda.hpp"

namespace
{
using namespace libewald;
void check(gpuError_t status)
{
    if (status != gpuSuccess) throw std::runtime_error(gpuGetErrorString(status));
}

// Rank-five float pairs exercise direct and shared preparation independently of
// the complete evaluator, keeping this numerical regression small to compile.
template <class Kernel>
LIBEWALD_HOST_DEVICE auto pair_values(const Kernel& kernel)
{
    SpatialDerivativeBundle<Kernel, 2> bundle(kernel);
    typename Kernel::coordinate_type   r;
    r(0) = .7f;
    r(1) = -.3f;
    r(2) = .5f;
    typename Kernel::source_type s;
    for (std::size_t c = 0; c < s.size; ++c) s.data()[c] = .02f * (int(c % 7) - 3);
    auto              pair = bundle.evaluate_real_space(r, s);
    const auto        mode = bundle.prepare_reciprocal_space(r).apply(s, s);
    Tensor<float, 30> result;
    for (std::size_t c = 0; c < 10; ++c)
    {
        result(c)      = pair.data()[c];
        result(10 + c) = mode.real.data()[c];
        result(20 + c) = mode.imaginary.data()[c];
    }
    return result;
}
template <class Kernel>
__global__ void pair_device(Kernel kernel, float* output)
{
    const auto result = pair_values(kernel);
    for (std::size_t c = 0; c < result.size; ++c) output[c] = result(c);
}
template <class Kernel>
void check_pair(const GpuExecutor& executor)
{
    Kernel           kernel(.7f);
    const auto       expected = pair_values(kernel);
    GpuBuffer<float> device(30, executor);
    pair_device<<<1, 1>>>(kernel, device.data());
    check(gpuGetLastError());
    std::array<float, 30> actual{};
    check(gpuMemcpy(actual.data(), device.data(), sizeof(actual), gpuMemcpyDeviceToHost));
    double error = 0, norm = 0;
    for (std::size_t c = 0; c < 30; ++c)
    {
        if (!std::isfinite(actual[c])) throw std::runtime_error("Nonfinite rank-five field");
        error += std::pow(double(actual[c]) - expected(c), 2);
        norm += std::pow(double(expected(c)), 2);
    }
    if (std::sqrt(error / norm) > 3e-5) throw std::runtime_error("Rank-five CPU/GPU mismatch");
}

// A nonseparable, operator-free kernel goes through both complete direct and
// PME plans. Its prepared map has no default constructor and is uploaded by value.
// The opt-in wrapper retains that two-channel core, without scalar factorization.
struct DecomposedCoupledYukawa : test_support::CoupledYukawa<float>
{
    using mesh_decomposition_kernel = DecomposedCoupledYukawa;

    auto mesh_decomposition() const
    {
        DifferentialMap<float, 2, 2, 0, 2> identity;
        identity.add(0, 0, {}, 1.f);
        identity.add(1, 1, {}, 1.f);
        return MeshDecomposition{
            identity, static_cast<const test_support::CoupledYukawa<float>&>(*this), identity};
    }
};

template <class Kernel = test_support::CoupledYukawa<float>>
void check_plans(const GpuExecutor&  gpu,
                 FftTransform        transform       = FftTransform::complex,
                 MeshDifferentiation differentiation = MeshDifferentiation::spectral)
{
    using R = float;
    const Kernel    kernel;
    OpenMPExecutor  cpu(2);
    Tensor<R, 3, 3> lattice;
    for (int a = 0; a < 3; ++a) lattice(a, a) = 6;
    if (differentiation == MeshDifferentiation::mesh_weights)
    {
        lattice(0, 1) = .43f;
        lattice(1, 2) = -.31f;
        lattice(2, 0) = .17f;
    }
    const PeriodicCell<R> cell(lattice);
    TensorField<R, 3>     positions(2);
    positions(1, 0) = 1.2f;
    positions(1, 1) = .4f;
    TensorField<R, 2> sources(2), expected(2);
    sources(0, 0) = .7f;
    sources(0, 1) = -.2f;
    sources(1, 0) = -.4f;
    sources(1, 1) = .8f;
    typename Kernel::zero_mode_context_type context{{}, cell.volume()};
    context.total(0) = .3f;
    context.total(1) = .6f;
    GpuBuffer<R> dp(6, gpu), ds(4, gpu), dr(4, gpu);
    check(gpuMemcpy(dp.data(), positions.data(), 6 * sizeof(R), gpuMemcpyHostToDevice));
    check(gpuMemcpy(ds.data(), sources.data(), 4 * sizeof(R), gpuMemcpyHostToDevice));
    TensorFieldView<const R, 3>       p(dp.data(), 2);
    TensorFieldView<const R, 2>       s(ds.data(), 2);
    TensorFieldView<R, 2>             r(dr.data(), 2);
    std::array                        cpu_out{FieldOutput<R>{expected.view(), context}};
    std::array                        gpu_out{FieldOutput<R>{r, context}};
    const std::vector<FieldKernel<R>> cpu_kernels{kernel};
    const std::vector<FieldKernel<R, GpuExecutor>> gpu_kernels{kernel};
    const auto                                     compare = [&](auto& cp, auto& gp)
    {
        auto cw = cp.make_workspace(cpu);
        auto gw = gp.make_workspace(gpu);
        for (auto stage :
             {EwaldStage::real_space, EwaldStage::reciprocal_space, EwaldStage::complete})
        {
            cp.evaluate_into(
                positions.view(), sources.view(), cpu_out, cw, AllPairsNeighborList(2), cpu, stage);
            gp.evaluate_into(p, s, gpu_out, gw, AllPairsNeighborList(2), gpu, stage);
            gpu.synchronize();
            std::array<R, 4> actual;
            check(gpuMemcpy(actual.data(), dr.data(), sizeof(actual), gpuMemcpyDeviceToHost));
            for (std::size_t c = 0; c < 4; ++c)
                if (!std::isfinite(actual[c]) || std::abs(actual[c] - expected.data()[c]) >
                                                     3e-5f * (1 + std::abs(expected.data()[c])))
                    throw std::runtime_error("Operator-free CPU/GPU plan mismatch");
        }
    };
    PreparedPlan direct_cpu(cell, EwaldCutoffs<R>{3, 2}, cpu_kernels, cpu);
    PreparedPlan direct_gpu(cell, EwaldCutoffs<R>{3, 2}, gpu_kernels, gpu);
    compare(direct_cpu, direct_gpu);
    const ParticleMeshParameters<R> parameters{{12, 12, 12}, {3, 2}, differentiation};
    PreparedPlan                    mesh_cpu(cell,
                                             parameters,
                                             cpu_kernels,
                                             FftwBackend<R>(2, transform),
                                             DynamicBSplineInterpolation<R>(4),
                                             cpu);
    PreparedPlan                    mesh_gpu(cell,
                                             parameters,
                                             gpu_kernels,
                                             GpuFftBackend<R>{transform},
                                             DynamicBSplineInterpolation<R>(4),
                                             gpu);
    compare(mesh_cpu, mesh_gpu);
    // Exercise shared reciprocal storage and device clear/add tasks independently
    // of the ordinary PME path. Two identical contributions must double the field.
    auto cpu_work = mesh_cpu.make_workspace(cpu);
    auto gpu_work = mesh_gpu.make_workspace(gpu);
    auto sum      = mesh_gpu.make_reciprocal_accumulator();
    auto sum_work = sum.make_workspace(gpu);
    mesh_cpu.evaluate_into(positions.view(),
                           sources.view(),
                           cpu_out,
                           cpu_work,
                           AllPairsNeighborList(2),
                           cpu,
                           EwaldStage::reciprocal_space);
    sum.clear(sum_work, gpu);
    mesh_gpu.accumulate_reciprocal(p, s, gpu_work, sum_work, gpu);
    const auto spectrum = mesh_gpu.source_spectrum(gpu_work);
    if (spectrum.components != 2 || spectrum.differentiation != differentiation ||
        spectrum.coefficients.size() != 2 * spectral_grid(parameters.grid, transform).point_count())
        throw std::runtime_error("Coupled core did not retain both mesh channels");
    if (differentiation == MeshDifferentiation::mesh_weights &&
        spectrum.source_map_signature.empty())
        throw std::runtime_error("Coupled core spectrum lost its source-map metadata");
    auto copied_work = mesh_gpu.make_workspace(gpu);
    mesh_gpu.accumulate_reciprocal_from_spectrum(
        mesh_gpu.source_spectrum(gpu_work), copied_work, sum_work, gpu);
    sum.evaluate_into(p, gpu_out, sum_work, gpu);
    gpu.synchronize();
    std::array<R, 4> accumulated;
    check(gpuMemcpy(accumulated.data(), dr.data(), sizeof(accumulated), gpuMemcpyDeviceToHost));
    for (std::size_t c = 0; c < 4; ++c)
        if (!std::isfinite(accumulated[c]) || std::abs(accumulated[c] - 2 * expected.data()[c]) >
                                                  3e-5f * (1 + std::abs(2 * expected.data()[c])))
            throw std::runtime_error("CPU/GPU reciprocal accumulator mismatch");
    lattice(0, 0) = R{8};
    const PeriodicCell<R> changed_cell(lattice);
    context.volume = changed_cell.volume();
    mesh_cpu.update_cell(changed_cell, cpu);
    mesh_gpu.update_cell(changed_cell, gpu);
    compare(mesh_cpu, mesh_gpu);
}
// Component-major fields have two sentinel entries after each component. Check
// both values and exact padding preservation after overwrite and additive gathers.
void check_padded_field(const std::vector<float>& actual,
                        const std::vector<float>& expected,
                        std::size_t               particles,
                        std::size_t               components,
                        float                     scale,
                        const char*               message)
{
    double error = 0, norm = 0;
    for (std::size_t c = 0; c < components; ++c)
        for (std::size_t p = 0; p < particles + 2; ++p)
        {
            const auto i = c * (particles + 2) + p;
            if (p >= particles)
            {
                if (actual[i] != 7.f || expected[i] != 7.f)
                    throw std::runtime_error("Differential gather overwrote field padding");
                continue;
            }
            const float reference = scale * expected[i];
            if (!std::isfinite(actual[i]) || !std::isfinite(reference) ||
                std::abs(actual[i] - reference) > 3e-5f * (1 + std::abs(reference)))
                throw std::runtime_error(message);
            error += std::pow(double(actual[i]) - reference, 2);
            norm += std::pow(double(reference), 2);
        }
    // Keep the comparison sensitive when high derivatives produce small fields.
    if (error > 1e-8 * norm + 1e-16) throw std::runtime_error(message);
}

void check_potential_accumulator(
    const GpuExecutor&  gpu,
    FftTransform        transform,
    MeshDifferentiation differentiation = MeshDifferentiation::spectral)
{
    using R      = float;
    using Base   = SymmetricMultipoleKernel<4, 1, R>;
    using Kernel = SpatialDerivativeBundle<Base, 4>;
    const Kernel         kernel(Base(.7f,
                                     {MultipoleKernelConvention::physical_potential,
                                      MultipoleResultConvention::electric_field}));
    const OpenMPExecutor cpu(2);
    Tensor<R, 3, 3>      lattice{};
    for (int a = 0; a < 3; ++a) lattice(a, a) = 6;
    lattice(0, 1) = .43f;
    lattice(1, 2) = -.31f;
    lattice(2, 0) = .17f;
    const PeriodicCell<R>                cell(lattice);
    const ParticleMeshParameters<R>      parameters{{8, 7, 9}, {3, 2}, differentiation};
    const DynamicBSplineInterpolation<R> interpolation(
        differentiation == MeshDifferentiation::mesh_weights ? 7 : 4);
    PreparedPlan      host(cell,
                           parameters,
                           std::vector<FieldKernel<R>>{kernel},
                           FftwBackend<R>(1, transform),
                           interpolation,
                           cpu);
    PreparedPlan      device(cell,
                             parameters,
                             std::vector<FieldKernel<R, GpuExecutor>>{kernel},
                             GpuFftBackend<R>(transform),
                             interpolation,
                             gpu);
    TensorField<R, 3> positions(2);
    positions(0, 0) = .37f;
    positions(0, 1) = .63f;
    positions(0, 2) = .91f;
    positions(1, 0) = 6.9f;
    positions(1, 1) = -.4f;
    positions(1, 2) = 1.2f;
    TensorField<R, 15> sources(2);
    for (std::size_t i = 0; i < 30; ++i) sources.data()[i] = .01f * (int(i % 7) - 3);
    std::vector<R>               expected(4 * 55, 7.f), actual(expected.size(), 7.f);
    TensorFieldView<R, 55>       expected_view(expected.data(), 2, {1, 4});
    GpuBuffer<R>                 dp(std::span<const R>(positions.data(), 6), gpu);
    GpuBuffer<R>                 ds(std::span<const R>(sources.data(), 30), gpu);
    GpuBuffer<R>                 dr(std::span<const R>(actual), gpu);
    TensorFieldView<const R, 3>  p(dp.data(), 2);
    TensorFieldView<const R, 15> s(ds.data(), 2);
    TensorFieldView<R, 55>       r(dr.data(), 2, {1, 4});
    std::array                   reference{FieldOutput<R>{expected_view}};
    std::array                   output{FieldOutput<R>{r}};
    auto                         hw = host.make_workspace(cpu);
    auto                         dw = device.make_workspace(gpu);
    host.evaluate_into(positions.view(),
                       sources.view(),
                       reference,
                       hw,
                       AllPairsNeighborList(2),
                       cpu,
                       EwaldStage::reciprocal_space);
    const auto compare = [&](R scale, const char* message)
    {
        gpu.synchronize();
        check(
            gpuMemcpy(actual.data(), dr.data(), actual.size() * sizeof(R), gpuMemcpyDeviceToHost));
        check_padded_field(actual, expected, 2, 55, scale, message);
    };
    device.evaluate_into(
        p, s, output, dw, AllPairsNeighborList(2), gpu, EwaldStage::reciprocal_space);
    compare(1.f, "CPU/GPU padded 55-component reciprocal mismatch");
    device.evaluate_into(p,
                         s,
                         output,
                         dw,
                         AllPairsNeighborList(2),
                         gpu,
                         EwaldStage::reciprocal_space,
                         WriteMode::add);
    compare(2.f, "CPU/GPU additive 55-component reciprocal mismatch");
    const auto        spectrum = device.source_spectrum(dw);
    const std::size_t channels = differentiation == MeshDifferentiation::mesh_weights ? 1 : 15;
    if (spectrum.components != channels || spectrum.differentiation != differentiation ||
        spectrum.coefficients.size() !=
            channels * spectral_grid(parameters.grid, transform).point_count())
        throw std::runtime_error("55-component source spectrum layout mismatch");
    auto sum  = device.make_factored_reciprocal_accumulator({}, gpu);
    auto work = sum.make_workspace(gpu);
    sum.clear(work, gpu);
    device.accumulate_reciprocal(p, s, dw, work, gpu, .7f);
    auto copied_work = device.make_workspace(gpu);
    device.accumulate_reciprocal_from_spectrum(
        device.source_spectrum(dw), copied_work, work, gpu, -.2f);
    sum.evaluate_into(p, output, work, gpu);
    compare(.5f, "CPU/GPU scalar-potential accumulator mismatch");
    sum.clear(work, gpu);
    device.accumulate_reciprocal_from_spectrum(
        device.source_spectrum(dw), copied_work, work, gpu, .5f);
    sum.evaluate_into(p, output, work, gpu, WriteMode::add);
    compare(1.f, "CPU/GPU additive scalar-potential accumulator mismatch");
}

// Different source ranks share a single potential channel and result map in
// weights mode. Compare their accumulated field with separate FFTW evaluations.
void check_weight_source_accumulation(const GpuExecutor& gpu, FftTransform transform)
{
    using R = float;
    // Zero-extra-derivative bundles explicitly share a physical output layout
    // across source ranks, while retaining only the three field components.
    using Dipole     = SpatialDerivativeBundle<SymmetricMultipoleKernel<1, 1, R>, 0>;
    using Quadrupole = SpatialDerivativeBundle<SymmetricMultipoleKernel<2, 1, R>, 0>;
    static_assert(Dipole::result_type::size == 3 && Quadrupole::result_type::size == 3);
    const Dipole         dipole(SymmetricMultipoleKernel<1, 1, R>(.7f));
    const Quadrupole     quadrupole(SymmetricMultipoleKernel<2, 1, R>(.7f));
    const OpenMPExecutor cpu(2);
    Tensor<R, 3, 3>      lattice{};
    for (std::size_t a = 0; a < 3; ++a) lattice(a, a) = 6;
    lattice(0, 1) = .43f;
    lattice(1, 2) = -.31f;
    lattice(2, 0) = .17f;
    const PeriodicCell<R>           cell(lattice);
    const ParticleMeshParameters<R> parameters{
        {8, 7, 9}, {3, 2}, MeshDifferentiation::mesh_weights};
    const DynamicBSplineInterpolation<R> interpolation(7);
    PreparedPlan                         host_dipole(cell,
                                                     parameters,
                                                     std::vector<FieldKernel<R>>{dipole},
                                                     FftwBackend<R>(1, transform),
                                                     interpolation,
                                                     cpu);
    PreparedPlan                         host_quadrupole(cell,
                                                         parameters,
                                                         std::vector<FieldKernel<R>>{quadrupole},
                                                         FftwBackend<R>(1, transform),
                                                         interpolation,
                                                         cpu);
    PreparedPlan          device_dipole(cell,
                                        parameters,
                                        std::vector<FieldKernel<R, GpuExecutor>>{dipole},
                                        GpuFftBackend<R>(transform),
                                        interpolation,
                                        gpu);
    PreparedPlan          device_quadrupole(cell,
                                            parameters,
                                            std::vector<FieldKernel<R, GpuExecutor>>{quadrupole},
                                            GpuFftBackend<R>(transform),
                                            interpolation,
                                            gpu);
    constexpr std::size_t n = 3;
    TensorField<R, 3>     positions(n), dipoles(n), dipole_field(n), quadrupole_field(n);
    TensorField<R, 6>     quadrupoles(n);
    for (std::size_t p = 0; p < n; ++p)
    {
        positions(p, 0) = -.37f + 3.2f * R(p);
        positions(p, 1) = .63f + .41f * R(p);
        positions(p, 2) = 6.91f - 2.3f * R(p);
        for (std::size_t c = 0; c < 3; ++c) dipoles(p, c) = .07f * R(int((p * 5 + c * 3) % 11) - 5);
        for (std::size_t c = 0; c < 6; ++c)
            quadrupoles(p, c) = .03f * R(int((p * 3 + c * 7) % 13) - 6);
    }
    auto hdw = host_dipole.make_workspace(cpu), hqw = host_quadrupole.make_workspace(cpu);
    auto ddw = device_dipole.make_workspace(gpu), dqw = device_quadrupole.make_workspace(gpu);
    host_dipole.evaluate_into(positions.view(),
                              dipoles.view(),
                              std::array{FieldOutput<R>{dipole_field.view()}},
                              hdw,
                              AllPairsNeighborList(n),
                              cpu,
                              EwaldStage::reciprocal_space);
    host_quadrupole.evaluate_into(positions.view(),
                                  quadrupoles.view(),
                                  std::array{FieldOutput<R>{quadrupole_field.view()}},
                                  hqw,
                                  AllPairsNeighborList(n),
                                  cpu,
                                  EwaldStage::reciprocal_space);
    std::vector<R> expected((n + 2) * 3, 7.f), actual(expected.size(), 7.f);
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t p = 0; p < n; ++p)
            expected[c * (n + 2) + p] = .7f * dipole_field(p, c) - .2f * quadrupole_field(p, c);
    GpuBuffer<R>                dp(std::span<const R>(positions.data(), 3 * n), gpu);
    GpuBuffer<R>                ds(std::span<const R>(dipoles.data(), 3 * n), gpu);
    GpuBuffer<R>                qs(std::span<const R>(quadrupoles.data(), 6 * n), gpu);
    GpuBuffer<R>                dr(std::span<const R>(actual), gpu);
    TensorFieldView<const R, 3> p(dp.data(), n), d(ds.data(), n);
    TensorFieldView<const R, 6> q(qs.data(), n);
    TensorFieldView<R, 3>       r(dr.data(), n, {1, n + 2});
    std::array                  output{FieldOutput<R>{r}};
    auto sum         = device_dipole.make_factored_reciprocal_accumulator({device_quadrupole}, gpu);
    auto work        = sum.make_workspace(gpu);
    auto dipole_copy = device_dipole.make_workspace(gpu),
         quadrupole_copy = device_quadrupole.make_workspace(gpu);
    for (int pass = 0; pass < 2; ++pass)
    {
        sum.clear(work, gpu);
        if (pass == 0)
        {
            device_dipole.accumulate_reciprocal(p, d, ddw, work, gpu, .7f);
            device_quadrupole.accumulate_reciprocal(p, q, dqw, work, gpu, -.2f);
        }
        else
        {
            device_dipole.accumulate_reciprocal_from_spectrum(
                device_dipole.source_spectrum(ddw), dipole_copy, work, gpu, .7f);
            device_quadrupole.accumulate_reciprocal_from_spectrum(
                device_quadrupole.source_spectrum(dqw), quadrupole_copy, work, gpu, -.2f);
        }
        for (const auto& spectrum :
             {device_dipole.source_spectrum(ddw), device_quadrupole.source_spectrum(dqw)})
            if (spectrum.components != 1 ||
                spectrum.differentiation != MeshDifferentiation::mesh_weights ||
                spectrum.coefficients.size() !=
                    spectral_grid(parameters.grid, transform).point_count())
                throw std::runtime_error("Multipole weight spectrum is not scalar");
        sum.evaluate_into(p, output, work, gpu, pass == 0 ? WriteMode::overwrite : WriteMode::add);
        gpu.synchronize();
        check(
            gpuMemcpy(actual.data(), dr.data(), actual.size() * sizeof(R), gpuMemcpyDeviceToHost));
        check_padded_field(actual,
                           expected,
                           n,
                           3,
                           R(pass + 1),
                           "CPU/GPU dipole-quadrupole weight accumulation mismatch");
    }
}

template <class Real>
void check_real_fft(const GpuExecutor& gpu)
{
    const GpuFftBackend<Real> real(FftTransform::real), complex;
    for (const GridShape shape : {GridShape{5, 6, 7}, GridShape{6, 5, 8}, GridShape{1, 2, 1}})
    {
        const auto count = 3 * shape.point_count();
        const auto half  = spectral_grid(shape, FftTransform::real);
        auto       rf    = real.make_plan(shape, 3, FftDirection::forward, gpu);
        auto       rb    = real.make_plan(shape, 3, FftDirection::backward, gpu);
        auto       cf    = complex.make_plan(shape, 3, FftDirection::forward, gpu);
        auto       cb    = complex.make_plan(shape, 3, FftDirection::backward, gpu);
        if (rf.required_buffer_size() != 3 * half.point_count())
            throw std::runtime_error("Incorrect native real FFT allocation");
        auto              actual   = real.make_buffer(rf.required_buffer_size(), gpu);
        auto              expected = complex.make_buffer(count, gpu);
        std::vector<Real> a(2 * actual.size()), b(2 * count);
        SpatialView<Real> spatial(a.data(), shape, 3, FftTransform::real);
        for (std::size_t i = 0; i < count; ++i)
            b[2 * i] = spatial.real(i) = Real(std::cos(.17 * double(i)));
        check(gpuMemcpy(
            actual.view().data(), a.data(), a.size() * sizeof(Real), gpuMemcpyHostToDevice));
        check(gpuMemcpy(
            expected.view().data(), b.data(), b.size() * sizeof(Real), gpuMemcpyHostToDevice));
        GpuBuffer<std::byte> scratch(std::max({rf.workspace_size(),
                                               rb.workspace_size(),
                                               cf.workspace_size(),
                                               cb.workspace_size()}),
                                     gpu);
        const auto           compare = [&](bool spectral)
        {
            gpu.synchronize();
            check(gpuMemcpy(
                a.data(), actual.view().data(), a.size() * sizeof(Real), gpuMemcpyDeviceToHost));
            check(gpuMemcpy(
                b.data(), expected.view().data(), b.size() * sizeof(Real), gpuMemcpyDeviceToHost));
            const double tolerance     = std::same_as<Real, float> ? 2e-3 : 1e-10;
            const auto   require_close = [&](Real x, Real y)
            {
                if (!std::isfinite(x) || std::abs(x - y) > tolerance)
                    throw std::runtime_error("Native real cuFFT/complex FFT mismatch");
            };
            if (spectral)
                for (std::size_t i = 0; i < actual.size(); ++i)
                {
                    const auto full = (i / half.z) * shape.z + i % half.z;
                    require_close(a[2 * i], b[2 * full]);
                    require_close(a[2 * i + 1], b[2 * full + 1]);
                }
            else
                for (std::size_t i = 0; i < count; ++i) require_close(spatial.real(i), b[2 * i]);
        };
        rf.execute(actual, {scratch.data(), scratch.size()}, gpu);
        cf.execute(expected, {scratch.data(), scratch.size()}, gpu);
        compare(true);
        rb.execute(actual, {scratch.data(), scratch.size()}, gpu);
        cb.execute(expected, {scratch.data(), scratch.size()}, gpu);
        compare(false);
    }
}

template <class Kernel>
void check_strain_preparation(const GpuExecutor& gpu, FftTransform kind = FftTransform::complex)
{
    using Real = libewald::detail::kernel_scalar_t<Kernel>;
    const OpenMPExecutor cpu(2);
    Tensor<Real, 3, 3>   lattice{};
    for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = Real{6};
    const PeriodicCell<Real>           cell(lattice);
    const ParticleMeshParameters<Real> parameters{{12, 12, 12}, {3, 2}};
    const Kernel                       kernel(Real{0.8});
    typename Kernel::result_type       weights{};
    for (std::size_t component = 0; component < weights.size; ++component)
        weights.data()[component] = Real{1};
    DynamicBSplineInterpolation<Real>                                         interpolation(4);
    PreparedReciprocalStrain<Kernel, OpenMPExecutor, decltype(interpolation)> reference(
        cell, parameters, kernel, weights, interpolation, cpu);
    PreparedReciprocalStrain<Kernel, GpuExecutor, decltype(interpolation)> prepared(
        cell, parameters, kernel, weights, interpolation, gpu, kind);
    for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = Real{8};
    const PeriodicCell<Real> changed_cell(lattice);
    prepared.update_cell(changed_cell, gpu);
    reference = decltype(reference)(changed_cell, parameters, kernel, weights, interpolation, cpu);
    const auto        count = parameters.grid.point_count() * 3;
    std::vector<Real> coefficients(2 * count);
    for (std::size_t i = 0; i < count; ++i) coefficients[2 * i] = Real{0.3};
    const auto         stored = spectral_grid(parameters.grid, kind).point_count() * 3;
    GpuBuffer<Real>    device_coefficients(std::span<const Real>(coefficients.data(), 2 * stored),
                                           gpu);
    MeshSpectrum<Real> host_spectrum{
        {coefficients.data(), count}, changed_cell, parameters.grid, 3};
    MeshSpectrum<Real> device_spectrum{
        {device_coefficients.data(), stored}, changed_cell, parameters.grid, 3, kind};
    auto                          host_work   = reference.make_workspace(cpu);
    auto                          device_work = prepared.make_workspace(gpu);
    Tensor<Real, 3, 3>            expected{};
    GpuBuffer<Tensor<Real, 3, 3>> result(1, gpu);
    reference.evaluate_into(host_spectrum, host_spectrum, &expected, host_work, cpu);
    prepared.evaluate_into(device_spectrum, device_spectrum, result.data(), device_work, gpu);
    gpu.synchronize();
    Tensor<Real, 3, 3> actual{};
    check(gpuMemcpy(&actual, result.data(), sizeof(actual), gpuMemcpyDeviceToHost));
    for (std::size_t component = 0; component < 9; ++component)
        if (!std::isfinite(actual.data()[component]) ||
            std::abs(actual.data()[component] - expected.data()[component]) >
                3e-5f * (1 + std::abs(expected.data()[component])))
            throw std::runtime_error("CPU/GPU reciprocal strain preparation mismatch");
}
void check_factored_strain(const GpuExecutor& gpu, FftTransform transform)
{
    using R             = float;
    using Interpolation = DynamicBSplineInterpolation<R>;
    using Host   = PreparedMultipoleReciprocalStrain<OpenMPExecutor, Interpolation, 1, 2, 3, 4>;
    using Device = PreparedMultipoleReciprocalStrain<GpuExecutor, Interpolation, 1, 2, 3, 4>;
    const OpenMPExecutor cpu(2);
    Tensor<R, 3, 3>      lattice{};
    for (int a = 0; a < 3; ++a) lattice(a, a) = 6;
    lattice(0, 1) = .3f;
    const PeriodicCell<R>           cell(lattice);
    const ParticleMeshParameters<R> parameters{{8, 7, 9}, {3, 2}};
    const auto                      stored = spectral_grid(parameters.grid, transform);
    std::array<std::vector<R>, 4>   coefficients;
    std::array<GpuBuffer<R>, 4>     buffers;
    const auto                      make_host = [&](std::size_t index)
    {
        const auto rank = index + 1, size = (rank + 1) * (rank + 2) / 2;
        auto&      data = coefficients[index];
        data.resize(2 * size * stored.point_count());
        ComplexView<R> values(data.data(), data.size() / 2);
        for (std::size_t c = 0; c < size; ++c)
            for (std::size_t i = 0; i < stored.point_count(); ++i)
            {
                const auto f = libewald::mesh::grid_frequency(parameters.grid,
                                                              i / (stored.y * stored.z),
                                                              (i / stored.z) % stored.y,
                                                              i % stored.z);
                const R    phase =
                    R(rank) * (.13f * f.x + .27f * f.y - .19f * f.z) + R(c) * .03f * f.x;
                values.real(c * stored.point_count() + i)      = .02f * R(c + 1) * std::cos(phase);
                values.imaginary(c * stored.point_count() + i) = -.02f * R(c + 1) * std::sin(phase);
            }
        buffers[index] = GpuBuffer<R>(std::span<const R>(data), gpu);
        return MeshSpectrum<R>{
            {data.data(), data.size() / 2}, cell, parameters.grid, size, transform};
    };
    Host::spectra_type spectra{make_host(0), make_host(1), make_host(2), make_host(3)};
    auto               device_spectra = spectra;
    for (std::size_t i = 0; i < 4; ++i)
        device_spectra[i].coefficients = {buffers[i].data(), buffers[i].size() / 2};
    Host                       host(cell, parameters, .7f, Interpolation(4), cpu, transform);
    Device                     device(cell, parameters, .7f, Interpolation(4), gpu, transform);
    auto                       hw = host.make_workspace(cpu);
    auto                       dw = device.make_workspace(gpu);
    const Host::weights_type   weights{.7f, -.3f, .2f, -.09f};
    Tensor<R, 3, 3>            expected{}, actual{};
    GpuBuffer<Tensor<R, 3, 3>> output(1, gpu);
    host.evaluate_into(spectra, weights, &expected, hw, cpu);
    device.evaluate_into(device_spectra, weights, output.data(), dw, gpu);
    gpu.synchronize();
    check(gpuMemcpy(&actual, output.data(), sizeof(actual), gpuMemcpyDeviceToHost));
    for (std::size_t ab = 0; ab < 9; ++ab)
        if (!std::isfinite(actual.data()[ab]) || std::abs(actual.data()[ab] - expected.data()[ab]) >
                                                     3e-5f * (1 + std::abs(expected.data()[ab])))
            throw std::runtime_error("CPU/GPU factored multipole strain mismatch");
}
// Compare the device's partitioned neighbour rows with the original per-target
// loop. Non-unit source/translation strides, an empty row, row lengths beyond a
// warp, padded outputs, and additive writes must all preserve the same fields.
template <class Kernel>
void check_parallel_realspace(const GpuExecutor& gpu, const Kernel& kernel, std::size_t n)
{
    using R          = typename Kernel::source_type::value_type;
    using Source     = typename Kernel::source_type;
    using Result     = typename Kernel::result_type;
    using SourceView = libewald::detail::field_view_for_tensor_t<Source>;
    using ResultView = libewald::detail::field_view_for_tensor_t<Result>;
    Tensor<R, 3, 3> lattice{};
    for (int a = 0; a < 3; ++a) lattice(a, a) = R{8};
    lattice(0, 1) = R{.3};
    const PeriodicCell<R> cell(lattice);
    TensorField<R, 3>     positions(n);
    std::vector<R>        sources(n * Source::size), expected(n * (Result::size + 2), R{7});
    for (std::size_t i = 0; i < n; ++i)
    {
        positions(i, 0) = R{.43} * R(i % 5);
        positions(i, 1) = R{.47} * R((i / 5) % 5);
        positions(i, 2) = R{.51} * R(i / 25);
        for (std::size_t c = 0; c < Source::size; ++c)
            sources[i * Source::size + c] = R{.001} * R(int((3 * i + c) % 11) - 5);
    }
    auto strides = ResultView(expected.data(), n).strides();
    strides[0] += 2;
    ResultView               expected_view(expected.data(), n, strides);
    SourceView               source_view(sources.data(), n);
    std::vector<std::size_t> offsets(2 * (n + 1)), indices, images;
    for (std::size_t i = 0; i < n; ++i)
    {
        offsets[2 * i] = indices.size() / 2;
        if (i == 1) continue;  // An empty row must overwrite with zero, or add zero.
        for (std::size_t j = 0; j < n; ++j)
        {
            indices.insert(indices.end(), {j, 0});
            images.insert(images.end(), {0, 0});
        }
    }
    offsets[2 * n] = indices.size() / 2;
    Tensor<R, 3>         translation{};
    ExternalNeighborList rows(
        offsets.data(), 2, indices.data(), 2, images.data(), 2, n, &translation, 1);
    GpuBuffer<R>           dp(3 * n, gpu), ds(sources.size(), gpu), dr(expected.size(), gpu);
    GpuBuffer<std::size_t> drows(offsets.size(), gpu), di(indices.size(), gpu),
        dt(images.size(), gpu);
    GpuBuffer<Tensor<R, 3>> translations(1, gpu);
    check(gpuMemcpy(dp.data(), positions.data(), 3 * n * sizeof(R), gpuMemcpyHostToDevice));
    check(gpuMemcpy(ds.data(), sources.data(), sources.size() * sizeof(R), gpuMemcpyHostToDevice));
    check(
        gpuMemcpy(dr.data(), expected.data(), expected.size() * sizeof(R), gpuMemcpyHostToDevice));
    check(gpuMemcpy(
        drows.data(), offsets.data(), offsets.size() * sizeof(std::size_t), gpuMemcpyHostToDevice));
    check(gpuMemcpy(
        di.data(), indices.data(), indices.size() * sizeof(std::size_t), gpuMemcpyHostToDevice));
    check(gpuMemcpy(
        dt.data(), images.data(), images.size() * sizeof(std::size_t), gpuMemcpyHostToDevice));
    ExternalNeighborList device_rows(
        drows.data(), 2, di.data(), 2, dt.data(), 2, n, translations.data(), 1);
    TensorFieldView<const R, 3> device_positions(dp.data(), n);
    SourceView                  device_sources(ds.data(), n);
    ResultView                  device_results(dr.data(), n, strides);
    const SerialExecutor        cpu;
    for (int pass = 0; pass < 2; ++pass)
    {
        const auto run = [&]<bool Add>()
        {
            using Reference = libewald::summation::RealSpaceTarget<Kernel,
                                                                   decltype(positions.view()),
                                                                   SourceView,
                                                                   ExternalNeighborList,
                                                                   ResultView,
                                                                   SerialExecutor,
                                                                   Add>;
            cpu.for_each(
                n,
                Reference{
                    cell, kernel, R{3}, positions.view(), source_view, rows, expected_view, {}});
            libewald::summation::submit_real_space_targets<Add>(cell,
                                                                kernel,
                                                                R{3},
                                                                device_positions,
                                                                device_sources,
                                                                device_rows,
                                                                device_results,
                                                                gpu);
        };
        if (pass == 0)
            run.template operator()<false>();
        else
            run.template operator()<true>();
        std::vector<R> actual(expected.size());
        check(
            gpuMemcpy(actual.data(), dr.data(), actual.size() * sizeof(R), gpuMemcpyDeviceToHost));
        const R tolerance = std::same_as<R, float> ? R{4e-5} : R{2e-11};
        for (std::size_t i = 0; i < actual.size(); ++i)
            if (!std::isfinite(actual[i]) ||
                std::abs(actual[i] - expected[i]) > tolerance * (R{1} + std::abs(expected[i])))
                throw std::runtime_error("Parallel real-space row mismatch");
    }
}
// Cached image identities must survive movement across a half-cell boundary.
void check_verlet_image_reuse(const GpuExecutor& gpu)
{
    using R = double;
    Tensor<R, 3, 3> lattice;
    for (int axis = 0; axis < 3; ++axis) lattice(axis, axis) = 2.;
    const PeriodicCell<R>  cell(lattice);
    std::array<R, 6>       positions{.99, 0., 0., 0., 0., 0.};
    const std::array<R, 2> charges{1., -1.};
    GpuBuffer<R>           p(6, gpu), q(2, gpu), output(2, gpu);
    check(gpuMemcpy(p.data(), positions.data(), sizeof(positions), gpuMemcpyHostToDevice));
    check(gpuMemcpy(q.data(), charges.data(), sizeof(charges), gpuMemcpyHostToDevice));
    const TensorFieldView<const R, 3>  points(p.data(), 2);
    const TensorFieldView<const R>     sources(q.data(), 2);
    VerletNeighborList<R, GpuExecutor> neighbors;
    neighbors.rebuild(cell, points, 1.2, .2, gpu);
    const std::vector<FieldKernel<R, GpuExecutor>> kernels{SymmetricMultipoleKernel<0, 0, R>(.3)};
    PreparedPlan     plan(cell, EwaldCutoffs<R>{1.2, 3.}, kernels, gpu);
    auto             work = plan.make_workspace(gpu);
    const std::array fields{FieldOutput<R>{TensorFieldView<R>(output.data(), 2), {}}};
    for (const R position : {1.01, -.99})
    {
        positions[0] = position;
        check(gpuMemcpy(p.data(), positions.data(), sizeof(positions), gpuMemcpyHostToDevice));
        if (neighbors.needs_rebuild(cell, points, 1.2, gpu))
            throw std::runtime_error("Unexpected rebuild inside the Verlet skin");
        std::array<R, 2> expected, actual;
        plan.evaluate_into(
            points, sources, fields, work, AllPairsNeighborList(2), gpu, EwaldStage::real_space);
        gpu.synchronize();
        check(gpuMemcpy(expected.data(), output.data(), sizeof(expected), gpuMemcpyDeviceToHost));
        plan.evaluate_into(
            points, sources, fields, work, neighbors.view(), gpu, EwaldStage::real_space);
        gpu.synchronize();
        check(gpuMemcpy(actual.data(), output.data(), sizeof(actual), gpuMemcpyDeviceToHost));
        for (std::size_t i = 0; i < actual.size(); ++i)
            if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > 1e-12)
                throw std::runtime_error("Cached GPU Verlet images changed across wrapping");
    }
}

// Test gathering independently of FFTs: odd meshes, periodic wrap, stencils
// larger than a mesh axis, and component-major outputs with padding.
template <class R, std::size_t Components>
void check_parallel_gather(const GpuExecutor& gpu)
{
    constexpr std::size_t n = 7;
    const GridShape       shape{6, 5, 7};
    Tensor<R, 3, 3>       lattice{};
    for (int a = 0; a < 3; ++a) lattice(a, a) = R{6};
    lattice(0, 1) = R{.3};
    const PeriodicCell<R> cell(lattice);
    TensorField<R, 3>     positions(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        positions(i, 0) = R{-1.3} + R{.71} * R(i);
        positions(i, 1) = R{6.9} + R{.11} * R(i);
        positions(i, 2) = R{.1} + R{.31} * R(i);
    }
    GpuBuffer<R> dp(3 * n, gpu), output((n + 2) * Components, gpu);
    check(gpuMemcpy(dp.data(), positions.data(), 3 * n * sizeof(R), gpuMemcpyHostToDevice));
    TensorFieldView<const R, 3> device_positions(dp.data(), n);
    for (auto transform : {FftTransform::complex, FftTransform::real})
    {
        const auto pitch = transform == FftTransform::real ? 2 * (shape.z / 2 + 1) : 2 * shape.z;
        std::vector<R> grid(Components * shape.x * shape.y * pitch, R{-99});
        SpatialView<R> mesh(grid.data(), shape, Components, transform);
        for (std::size_t i = 0; i < mesh.size(); ++i) mesh.real(i) = R(int(i % 31) - 15) * R{.03};
        GpuBuffer<R> device_grid(grid.size(), gpu);
        check(gpuMemcpy(
            device_grid.data(), grid.data(), grid.size() * sizeof(R), gpuMemcpyHostToDevice));
        SpatialView<R> device_mesh(device_grid.data(), shape, Components, transform);
        for (auto order : {2, 5, 8})
        {
            const DynamicBSplineInterpolation<R> interpolation(order);
            std::vector<R> expected((n + 2) * Components, R{7}), actual(expected.size());
            TensorFieldView<R, Components> expected_view(expected.data(), n, {1, n + 2});
            TensorFieldView<R, Components> output_view(output.data(), n, {1, n + 2});
            check(gpuMemcpy(output.data(),
                            expected.data(),
                            expected.size() * sizeof(R),
                            gpuMemcpyHostToDevice));
            const auto run = [&]<bool Add>()
            {
                libewald::mesh::submit_mesh_gather<Add>(interpolation,
                                                        cell,
                                                        shape,
                                                        positions.view(),
                                                        mesh,
                                                        expected_view,
                                                        SerialExecutor{});
                libewald::mesh::submit_device_gather<Tensor<R, Components>, Add>(
                    interpolation, cell, shape, device_positions, output_view, device_mesh, gpu);
            };
            run.template operator()<false>();
            run.template operator()<true>();
            check(gpuMemcpy(
                actual.data(), output.data(), actual.size() * sizeof(R), gpuMemcpyDeviceToHost));
            const R tolerance = std::same_as<R, float> ? R{3e-6} : R{3e-13};
            for (std::size_t i = 0; i < actual.size(); ++i)
                if (!std::isfinite(actual[i]) ||
                    std::abs(actual[i] - expected[i]) > tolerance * (R{1} + std::abs(expected[i])))
                    throw std::runtime_error("Parallel mesh gather mismatch");
        }
    }
}
}  // namespace
int main()
{
    int count{};
    if (gpuGetDeviceCount(&count) != gpuSuccess || count == 0) return 77;
    try
    {
        const test_support::GpuExecutor gpu(0);
        check_verlet_image_reuse(gpu);
        check_parallel_gather<double, 19>(gpu);
        check_parallel_gather<float, 55>(gpu);
        check_parallel_realspace(gpu,
                                 SpatialDerivativeBundle<SymmetricMultipoleKernel<2, 1, double>, 2>(
                                     SymmetricMultipoleKernel<2, 1, double>(.7)),
                                 67);
        check_parallel_realspace(gpu,
                                 SpatialDerivativeBundle<SymmetricMultipoleKernel<4, 1, float>, 4>(
                                     SymmetricMultipoleKernel<4, 1, float>(.7f)),
                                 9);
        check_pair<libewald::CartesianMultipoleKernel<5, 0, float>>(gpu);
        check_pair<libewald::SymmetricMultipoleKernel<5, 0, float>>(gpu);
        check_pair<libewald::TesseralMultipoleKernel<5, 0, float>>(gpu);
        check_plans(gpu);
        check_plans(gpu, libewald::FftTransform::real);
        check_potential_accumulator(gpu, FftTransform::complex);
        check_potential_accumulator(gpu, FftTransform::real);
        for (const auto transform : {FftTransform::complex, FftTransform::real})
        {
            check_potential_accumulator(gpu, transform, MeshDifferentiation::mesh_weights);
            check_weight_source_accumulation(gpu, transform);
            check_plans<DecomposedCoupledYukawa>(gpu, transform, MeshDifferentiation::mesh_weights);
        }
        check_factored_strain(gpu, FftTransform::complex);
        check_factored_strain(gpu, FftTransform::real);
        check_real_fft<float>(gpu);
        check_real_fft<double>(gpu);
        check_strain_preparation<SymmetricMultipoleKernel<1, 1, float>>(gpu);
        check_strain_preparation<CartesianMultipoleKernel<1, 1, float>>(gpu);
        check_strain_preparation<SymmetricMultipoleKernel<1, 1, float>>(gpu, FftTransform::real);
        check_strain_preparation<CartesianMultipoleKernel<1, 1, float>>(gpu, FftTransform::real);
        std::puts(
            "Required kernel API: rank-five pairs, direct/PME plans, and spectral/weight "
            "accumulation with padded additive outputs passed");
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
