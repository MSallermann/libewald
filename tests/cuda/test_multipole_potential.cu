#include "../common/gpu_backend.hpp"
using namespace test_support;

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>

#include "../common/kernel_value.hpp"

namespace
{
void check_cuda(gpuError_t status)
{
    if (status != gpuSuccess)
    {
        std::fprintf(stderr, "%s\n", gpuGetErrorString(status));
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
    const Kernel&                                             kernel,
    const libewald::SpatialDerivativeBundle<Kernel, 1>&       bundle,
    const libewald::detail::prepared_self_operator_t<Kernel>& self)
{
    typename Kernel::coordinate_type r;
    r(0) = 0.7;
    r(1) = -0.4;
    r(2) = 0.6;
    typename Kernel::source_type source;
    for (std::size_t c = 0; c < source.size; ++c) source.data()[c] = 0.2 + 0.03 * c;
    libewald::Tensor<double, 25> result;
    result(0)             = first_component(kernel.evaluate_real_space(r, source));
    const auto derivative = kernel.template spatial_derivative<1>();
    const auto gradient   = derivative.evaluate_real_space(r, source);
    for (std::size_t a = 0; a < 3; ++a) result(1 + a) = gradient.data()[a];
    const auto device_self  = kernel.prepare_self();
    const auto device_value = device_self.apply(source);
    result(3)               = first_component(device_value);
    const auto host_value   = self.apply(source);
    for (std::size_t c = 0; c < host_value.size; ++c)
        result(4) += device_value.data()[c] - host_value.data()[c];
    const auto reciprocal = bundle.prepare_reciprocal_space(r).apply(source, source);
    result(5)             = first_component(reciprocal.real);
    result(6)             = first_component(reciprocal.imaginary);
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
    const auto values   = bundle.evaluate_real_space(r, source);
    const auto boundary = kernel_test::zero_mode(bundle, context, r);
    for (std::size_t c = 0; c < 4; ++c)
    {
        result(17 + c) = values.data()[c];
        result(21 + c) = boundary.data()[c];
    }
    return result;
}

template <class Kernel>
__global__ void evaluate_device(Kernel                                             kernel,
                                libewald::SpatialDerivativeBundle<Kernel, 1>       bundle,
                                libewald::detail::prepared_self_operator_t<Kernel> self,
                                double*                                            output)
{
    const auto result = evaluate<Kernel>(kernel, bundle, self);
    for (std::size_t c = 0; c < result.size; ++c) output[c] = result(c);
}

template <class Kernel>
void compare(double* device, libewald::MultipoleOptions options = {})
{
    const Kernel                                       kernel(0.7, options);
    const libewald::SpatialDerivativeBundle<Kernel, 1> bundle(kernel);
    const auto                                         self = kernel.prepare_self();
    const auto expected = evaluate<Kernel>(kernel, bundle, self);
    evaluate_device<Kernel><<<1, 1>>>(kernel, bundle, self, device);
    check_cuda(gpuGetLastError());
    double actual[25];
    check_cuda(gpuMemcpy(actual, device, sizeof actual, gpuMemcpyDeviceToHost));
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
    if (gpuGetDeviceCount(&count) != gpuSuccess || count == 0) return 77;
    double* device = nullptr;
    check_cuda(gpuMalloc(&device, 25 * sizeof(double)));
    compare_representations<0>(device);
    compare_representations<1>(device);
    compare_representations<2>(device);
    compare_representations<3>(device);
    compare_representations<4>(device);
    check_cuda(gpuFree(device));
    std::puts(
        "GPU potential/field kernels, derivatives and boundary terms passed for source ranks 0-4");
}
