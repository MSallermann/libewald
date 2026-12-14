#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <libewald/backends/cufft.hpp>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>

#include "../common/coupled_yukawa_cuda.hpp"

namespace
{
using namespace libewald;
void check(cudaError_t status)
{
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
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
void check_pair(const CudaExecutor& executor)
{
    Kernel            kernel(.7f);
    const auto        expected = pair_values(kernel);
    CudaBuffer<float> device(30, executor);
    pair_device<<<1, 1>>>(kernel, device.data());
    check(cudaGetLastError());
    std::array<float, 30> actual{};
    check(cudaMemcpy(actual.data(), device.data(), sizeof(actual), cudaMemcpyDeviceToHost));
    double error = 0, norm = 0;
    for (std::size_t c = 0; c < 30; ++c)
    {
        if (!std::isfinite(actual[c])) throw std::runtime_error("Nonfinite rank-five field");
        error += std::pow(double(actual[c]) - expected(c), 2);
        norm += std::pow(double(expected(c)), 2);
    }
    if (std::sqrt(error / norm) > 3e-5) throw std::runtime_error("Rank-five CPU/CUDA mismatch");
}

// A nonseparable, operator-free kernel goes through both complete direct and
// PME plans. Its prepared map has no default constructor and is uploaded by value.
void check_plans(const CudaExecutor& gpu)
{
    using R      = float;
    using Kernel = test_support::CoupledYukawa<R>;
    const Kernel    kernel;
    OpenMPExecutor  cpu(2);
    Tensor<R, 3, 3> lattice;
    for (int a = 0; a < 3; ++a) lattice(a, a) = 6;
    const PeriodicCell<R> cell(lattice);
    TensorField<R, 3>     positions(2);
    positions(1, 0) = 1.2f;
    positions(1, 1) = .4f;
    TensorField<R, 2> sources(2), expected(2);
    sources(0, 0) = .7f;
    sources(0, 1) = -.2f;
    sources(1, 0) = -.4f;
    sources(1, 1) = .8f;
    Kernel::zero_mode_context_type context{{}, cell.volume()};
    context.total(0) = .3f;
    context.total(1) = .6f;
    CudaBuffer<R> dp(6, gpu), ds(4, gpu), dr(4, gpu);
    check(cudaMemcpy(dp.data(), positions.data(), 6 * sizeof(R), cudaMemcpyHostToDevice));
    check(cudaMemcpy(ds.data(), sources.data(), 4 * sizeof(R), cudaMemcpyHostToDevice));
    TensorFieldView<const R, 3>       p(dp.data(), 2);
    TensorFieldView<const R, 2>       s(ds.data(), 2);
    TensorFieldView<R, 2>             r(dr.data(), 2);
    std::array                        cpu_out{FieldOutput<R>{expected.view(), context}};
    std::array                        gpu_out{FieldOutput<R>{r, context}};
    const std::vector<FieldKernel<R>> cpu_kernels{kernel};
    const std::vector<FieldKernel<R, CudaExecutor>> gpu_kernels{kernel};
    const auto                                      compare = [&](auto& cp, auto& gp)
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
            check(cudaMemcpy(actual.data(), dr.data(), sizeof(actual), cudaMemcpyDeviceToHost));
            for (std::size_t c = 0; c < 4; ++c)
                if (!std::isfinite(actual[c]) || std::abs(actual[c] - expected.data()[c]) >
                                                     3e-5f * (1 + std::abs(expected.data()[c])))
                    throw std::runtime_error("Operator-free CPU/CUDA plan mismatch");
        }
    };
    PreparedPlan direct_cpu(cell, EwaldCutoffs<R>{3, 2}, cpu_kernels, cpu);
    PreparedPlan direct_gpu(cell, EwaldCutoffs<R>{3, 2}, gpu_kernels, gpu);
    compare(direct_cpu, direct_gpu);
    const ParticleMeshParameters<R> parameters{{12, 12, 12}, 2, 3};
    PreparedPlan                    mesh_cpu(
        cell, parameters, cpu_kernels, FftwBackend<R>(2), DynamicBSplineInterpolation<R>(4), cpu);
    PreparedPlan mesh_gpu(
        cell, parameters, gpu_kernels, CufftBackend<R>{}, DynamicBSplineInterpolation<R>(4), gpu);
    compare(mesh_cpu, mesh_gpu);
}
}  // namespace
int main()
{
    int count{};
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    try
    {
        const libewald::CudaExecutor gpu(0);
        check_pair<libewald::CartesianMultipoleKernel<5, 0, float>>(gpu);
        check_pair<libewald::SymmetricMultipoleKernel<5, 0, float>>(gpu);
        check_pair<libewald::TesseralMultipoleKernel<5, 0, float>>(gpu);
        check_plans(gpu);
        std::puts(
            "Required kernel API: rank-five float pairs and operator-free direct/PME plans passed");
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
