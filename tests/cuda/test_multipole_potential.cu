#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <libewald/detail/kernel_contraction.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>

#include "../common/kernel_value.hpp"

namespace
{
void check_cuda(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template <class Value>
LIBEWALD_HOST_DEVICE double first_component(const Value& value)
{
    return value.data()[0];
}

// Exercise scalar contractions, derivative factories, packed bundles, and
// position-dependent boundary terms in device code, independently of the ABI.
template <class Kernel>
LIBEWALD_HOST_DEVICE libewald::Tensor<double, 25> evaluate(
    const Kernel&                                       kernel,
    const libewald::SpatialDerivativeBundle<Kernel, 1>& bundle,
    const typename Kernel::self_operator_type&          self)
{
    typename Kernel::coordinate_type r;
    r(0) = 0.7;
    r(1) = -0.4;
    r(2) = 0.6;
    typename Kernel::source_type source;
    for (std::size_t c = 0; c < source.size; ++c) source.data()[c] = 0.2 + 0.03 * c;
    libewald::Tensor<double, 25> result;
    result(0) = first_component(
        libewald::detail::contract_with_kernel(kernel, kernel_test::real_space(kernel, r), source));
    const auto derivative = kernel.template spatial_derivative<1>();
    const auto gradient   = libewald::detail::contract_with_kernel(
        derivative, kernel_test::real_space(derivative, r), source);
    for (std::size_t a = 0; a < 3; ++a) result(1 + a) = gradient.data()[a];
    typename Kernel::self_operator_type device_self;
    kernel.self(libewald::detail::kernel_output(device_self));
    result(4) =
        first_component(libewald::detail::contract_with_kernel(kernel, device_self, source));
    // The host-prepared operator is an independent check of device self evaluation.
    for (std::size_t c = 0; c < self.size; ++c) result(4) += device_self.data()[c] - self.data()[c];
    const auto reciprocal = kernel_test::reciprocal_space(kernel, r);
    if constexpr (requires {
                      reciprocal.real;
                      reciprocal.imaginary;
                  })
    {
        result(5) = first_component(
            libewald::detail::contract_with_kernel(kernel, reciprocal.real, source));
        result(6) = first_component(
            libewald::detail::contract_with_kernel(kernel, reciprocal.imaginary, source));
    }
    else
        result(5) =
            first_component(libewald::detail::contract_with_kernel(kernel, reciprocal, source));
    typename Kernel::zero_mode_context_type context;
    context.volume                = 7.;
    context.external_permittivity = 1.;
    context.total_dipole(0)       = 0.4;
    context.total_dipole(1)       = -0.2;
    result(7)                     = first_component(kernel_test::zero_mode(kernel, context, r));
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = 0; b < 3; ++b)
            result(8 + 3 * a + b) =
                first_component(kernel_test::zero_mode_strain(kernel, context, r, a, b));
    const auto values   = bundle.contract(kernel_test::real_space(bundle, r), source);
    const auto boundary = kernel_test::zero_mode(bundle, context, r);
    for (std::size_t c = 0; c < 4; ++c)
    {
        result(17 + c) = values.data()[c];
        result(21 + c) = boundary.data()[c];
    }
    return result;
}

template <class Kernel>
__global__ void evaluate_device(Kernel                                       kernel,
                                libewald::SpatialDerivativeBundle<Kernel, 1> bundle,
                                typename Kernel::self_operator_type          self,
                                double*                                      output)
{
    const auto result = evaluate<Kernel>(kernel, bundle, self);
    for (std::size_t c = 0; c < result.size; ++c) output[c] = result(c);
}

template <class Kernel>
void compare(double* device, libewald::MultipoleOptions options = {})
{
    const Kernel                                       kernel(0.7, options);
    const libewald::SpatialDerivativeBundle<Kernel, 1> bundle(kernel);
    const auto                                         self = kernel_test::self(kernel);
    const auto expected = evaluate<Kernel>(kernel, bundle, self);
    evaluate_device<Kernel><<<1, 1>>>(kernel, bundle, self, device);
    check_cuda(cudaGetLastError());
    double actual[25];
    check_cuda(cudaMemcpy(actual, device, sizeof actual, cudaMemcpyDeviceToHost));
    for (std::size_t c = 0; c < expected.size; ++c)
        if (!std::isfinite(actual[c]) ||
            std::abs(actual[c] - expected(c)) > 2e-10 * (1 + std::abs(expected(c))))
        {
            std::fprintf(stderr,
                         "source rank %zu, component %zu: GPU %.17g, CPU %.17g\n",
                         Kernel::multipole_order,
                         c,
                         actual[c],
                         expected(c));
            std::exit(1);
        }
}

template <std::size_t Rank>
void compare_representations(double* device)
{
    compare<libewald::CartesianMultipoleKernel<Rank>>(device);
    compare<libewald::SymmetricMultipoleKernel<Rank>>(device);
    compare<libewald::TesseralMultipoleKernel<Rank>>(device);
    for (const auto convention : {libewald::MultipoleKernelConvention::physical_potential,
                                  libewald::MultipoleKernelConvention::raw_derivative})
    {
        const libewald::MultipoleOptions options{
            convention, libewald::MultipoleResultConvention::electric_field};
        compare<libewald::CartesianMultipoleKernel<Rank, 1>>(device, options);
        compare<libewald::SymmetricMultipoleKernel<Rank, 1>>(device, options);
        compare<libewald::TesseralMultipoleKernel<Rank, 1>>(device, options);
    }
}
}  // namespace

int main()
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    double* device = nullptr;
    check_cuda(cudaMalloc(&device, 25 * sizeof(double)));
    compare_representations<0>(device);
    compare_representations<1>(device);
    compare_representations<2>(device);
    compare_representations<3>(device);
    compare_representations<4>(device);
    check_cuda(cudaFree(device));
    std::puts(
        "CUDA potential/field kernels, derivatives and boundary terms passed for source ranks 0-4");
}
