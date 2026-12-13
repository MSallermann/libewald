#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/strain.hpp>
#include <libewald/execution/cuda.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <libewald/kernels/yukawa.hpp>

namespace
{
template <class Kernel>
LIBEWALD_HOST_DEVICE void evaluate(const Kernel& kernel, double* output)
{
    typename Kernel::coordinate_type r;
    r(0) = 0.7;
    r(1) = -0.3;
    r(2) = 0.4;
    typename Kernel::zero_mode_context_type context;
    if constexpr (requires { context.total_charge; })
    {
        context.total_charge = 1.3;
        context.volume       = 8;
    }
    using View = libewald::TensorView<double>;
    kernel.real_space(r, View(output));
    kernel.reciprocal_space(r, View(output + 1));
    kernel.self(View(output + 2));
    kernel.zero_mode(context, r, View(output + 3));
    kernel.real_space_strain(r, 1, 0, View(output + 4));
    kernel.reciprocal_space_strain(r, 1, 0, View(output + 5));
    kernel.self_strain(0, 0, View(output + 6));
    kernel.zero_mode_strain(context, r, 0, 0, View(output + 7));
}
template <class Kernel>
__global__ void run(Kernel kernel, double* output)
{
    evaluate(kernel, output);
}

template <class Kernel>
bool check(const Kernel& kernel, double* device)
{
    double expected[8], actual[8];
    evaluate(kernel, expected);
    // Nonzero output detects hooks which fail to overwrite zero-valued entries.
    if (cudaMemset(device, 0x7f, sizeof actual) != cudaSuccess) return false;
    run<<<1, 1>>>(kernel, device);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpy(actual, device, sizeof actual, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    for (int i = 0; i < 8; ++i)
        if (!std::isfinite(actual[i]) ||
            std::abs(actual[i] - expected[i]) > 1e-12 * (1 + std::abs(expected[i])))
            return false;
    return true;
}
template <class Strain>
LIBEWALD_HOST_DEVICE void evaluate_strain(const Strain& kernel, double* output)
{
    typename Strain::coordinate_type r;
    r(0) = 0.7;
    r(1) = -0.3;
    r(2) = 0.4;
    typename Strain::source_type source;
    for (std::size_t c = 0; c < source.size; ++c) source.data()[c] = 0.2 + 0.03 * c;
    typename Strain::real_space_operator_type       real;
    typename Strain::reciprocal_space_operator_type reciprocal;
    typename Strain::self_operator_type             self;
    typename Strain::zero_mode_context_type         context;
    context.volume                = 8;
    context.external_permittivity = 1;
    context.total_dipole(0)       = 0.4;
    typename Strain::result_type zero;
    kernel.real_space(r, libewald::detail::kernel_output(real));
    kernel.reciprocal_space(r, libewald::detail::kernel_output(reciprocal));
    kernel.self(libewald::detail::kernel_output(self));
    kernel.zero_mode(context, r, zero.view());
    const auto     a     = kernel.contract(real, source);
    const auto     b     = kernel.contract(reciprocal.real, source);
    const auto     c     = kernel.contract(reciprocal.imaginary, source);
    const auto     d     = kernel.contract(self, source);
    constexpr auto count = Strain::result_type::size;
    for (std::size_t i = 0; i < count; ++i)
    {
        output[i]             = a.data()[i];
        output[count + i]     = b.data()[i];
        output[2 * count + i] = c.data()[i];
        output[3 * count + i] = d.data()[i];
        output[4 * count + i] = zero.data()[i];
    }
}
template <class Strain>
__global__ void run_strain(Strain kernel, double* output)
{
    evaluate_strain(kernel, output);
}
template <class Kernel>
bool check_strain(const Kernel& base)
{
    const libewald::StrainDerivativeKernel kernel(base);
    constexpr auto                         count = 5 * decltype(kernel)::result_type::size;
    std::array<double, count>              expected{}, actual{};
    evaluate_strain(kernel, expected.data());
    libewald::CudaExecutor       executor(0);
    libewald::CudaBuffer<double> device(count, executor);
    run_strain<<<1, 1>>>(kernel, device.data());
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpy(actual.data(), device.data(), sizeof actual, cudaMemcpyDeviceToHost) !=
            cudaSuccess)
        return false;
    for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(actual[i]) ||
            std::abs(actual[i] - expected[i]) > 1e-12 * (1 + std::abs(expected[i])))
            return false;
    return true;
}
// Exercise both uniform broadcast and position-dependent dispatch on device.
template <std::size_t D>
bool check_prepared_zero_mode()
{
    using namespace libewald;
    using Kernel = CartesianMultipoleKernel<1, D>;
    CudaExecutor         executor(0);
    Tensor<double, 3, 3> lattice;
    for (std::size_t a = 0; a < 3; ++a) lattice(a, a) = 2;
    PeriodicCell<double> cell(lattice);
    using Field = FieldKernel<double, CudaExecutor>;
    const Kernel       kernel(0.7);
    std::vector<Field> kernels{kernel};
    PreparedPlan       plan(cell, EwaldCutoffs<double>{1, 1}, kernels, executor);
    auto               workspace = plan.make_workspace(executor);
    CudaBuffer<double> positions(3, executor), sources(3, executor),
        values(Kernel::result_type::size, executor);
    TensorFieldView<const double, 3> p(positions.data(), 1), source(sources.data(), 1);
    detail::field_view_for_tensor_t<typename Kernel::result_type> result(values.data(), 1);
    typename Kernel::zero_mode_context_type                       context;
    context.volume                = cell.volume();
    context.external_permittivity = 1;
    context.total_dipole(0)       = 1;
    typename Kernel::coordinate_type position;
    position(0) = 1.5;
    if (cudaMemcpy(positions.data(), position.data(), 3 * sizeof(double), cudaMemcpyHostToDevice) !=
        cudaSuccess)
        return false;
    typename Kernel::result_type expected;
    kernel.zero_mode(context, position, expected.view());
    std::array outputs{FieldOutput<double>{result, context}};
    plan.evaluate_into(p,
                       source,
                       outputs,
                       workspace,
                       AllPairsNeighborList(1),
                       executor,
                       EwaldStage::zero_mode,
                       WriteMode::overwrite);
    plan.evaluate_into(p,
                       source,
                       outputs,
                       workspace,
                       AllPairsNeighborList(1),
                       executor,
                       EwaldStage::zero_mode,
                       WriteMode::add);
    executor.synchronize();
    double actual[Kernel::result_type::size];
    if (cudaMemcpy(actual, values.data(), sizeof actual, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
        if (std::abs(actual[c] - 2 * expected.data()[c]) > 1e-12) return false;
    return true;
}
}  // namespace
int main()
{
    int devices{};
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    double* output{};
    if (cudaMalloc(&output, 8 * sizeof(double)) != cudaSuccess) return 1;
    const bool good   = check(libewald::CoulombPotentialKernel<>(0.7), output) &&
                        check(libewald::YukawaChargeKernel<>(0.7, 0.4), output);
    const auto status = cudaFree(output);
    if (!good || status != cudaSuccess || !check_prepared_zero_mode<0>() ||
        !check_prepared_zero_mode<1>() ||
        !check_strain(libewald::CartesianMultipoleKernel<2, 1>(0.7)) ||
        !check_strain(libewald::SymmetricMultipoleKernel<2, 1>(0.7)) ||
        !check_strain(libewald::TesseralMultipoleKernel<2, 1>(0.7)))
        return 1;
    std::puts("CUDA scalar kernel output and strain hooks passed");
}
