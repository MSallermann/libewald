/** Focused high-rank exports for testing the generic reduction ABI. */
#include <libewald/c/export.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>

extern "C" ew_status test_reciprocal_kernel(unsigned kind, int strain, ew_kernel** out)
{
    using namespace libewald;
    const auto make = [&]<class K>()
    {
        if (strain)
            return c_api::export_kernel<OpenMPExecutor>(
                out, "test.multipole.f64", [] { return StrainDerivativeKernel{K(0.8)}; });
        return c_api::export_kernel<OpenMPExecutor>(
            out, "test.multipole.f64", [] { return K(0.8); });
    };
    if (kind == 0) return make.template operator()<SymmetricMultipoleKernel<4, 1>>();
    if (kind == 1) return make.template operator()<TesseralMultipoleKernel<4, 1>>();
    if (kind == 2) return make.template operator()<SymmetricMultipoleKernel<2, 0>>();
    return ew_report_error(EW_INVALID_ARGUMENT, "Unknown test kernel");
}
