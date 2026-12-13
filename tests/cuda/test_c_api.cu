#include <cuda_runtime.h>
#include <libewald/c/api.h>
#include <libewald/c/kernels/multipole.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <type_traits>

#include "../common/kernel_value.hpp"

#define REQUIRE_C(x)                                                                           \
    do                                                                                         \
    {                                                                                          \
        if (!(x))                                                                              \
        {                                                                                      \
            std::fprintf(stderr, "%s:%d: %s (%s)\n", __FILE__, __LINE__, #x, ew_last_error()); \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)
#define OK(x) REQUIRE_C((x) == EW_OK)
#define CUDA_OK(x) REQUIRE_C((x) == cudaSuccess)
template <class R>
using Cartesian = libewald::CartesianMultipoleKernel<1, 1, R>;

// Exercise derivative construction and zero modes in actual device code.
// Host-only annotations here can otherwise remain warnings in exported bundles.
template <class R>
__global__ void cartesian_device_calls(libewald::SpatialDerivativeBundle<Cartesian<R>, 1> bundle,
                                       libewald::MultipoleZeroModeContext<R>              context,
                                       R*                                                 output)
{
    const Cartesian<R> kernel(R(.8));
    const auto         values = kernel_test::zero_mode(bundle, context);
    const auto         strain = kernel_test::zero_mode_strain(kernel, context, 0, 0);
    const auto         field  = kernel_test::zero_mode(kernel, context);
    for (std::size_t i = 0; i < 12; ++i) output[i] = values.data()[i];
    for (std::size_t i = 0; i < 3; ++i)
    {
        output[12 + i] = strain.data()[i];
        output[15 + i] = field.data()[i];
    }
}

template <class R>
void run(ew_method method)
{
    constexpr ew_scalar_type precision = std::is_same_v<R, float> ? EW_FLOAT32 : EW_FLOAT64;
    cudaStream_t             stream{};
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    ew_executor *cpu = nullptr, *gpu = nullptr;
    OK(ew_executor_create(EW_OPENMP, 2, -1, nullptr, &cpu));
    OK(ew_executor_create(EW_CUDA, 0, 0, stream, &gpu));
    ew_kernel *ck[2]{}, *gk[2]{};
    for (unsigned d = 0; d < 2; ++d)
    {
        const ew_multipole_kernel_options cpu_options{EW_ABI_VERSION,
                                                      sizeof(ew_multipole_kernel_options),
                                                      .8,
                                                      1,
                                                      d + 1,
                                                      precision,
                                                      EW_OPENMP,
                                                      EW_KERNEL_DEFAULT};
        const ew_multipole_kernel_options cuda_options{EW_ABI_VERSION,
                                                       sizeof(ew_multipole_kernel_options),
                                                       .8,
                                                       1,
                                                       d + 1,
                                                       precision,
                                                       EW_CUDA,
                                                       EW_KERNEL_DEFAULT};
        OK(ew_cartesian_multipole_create(&cpu_options, &ck[d]));
        OK(ew_cartesian_multipole_create(&cuda_options, &gk[d]));
    }
    ew_cell         cell{{6, 0, 0, 0, 6, 0, 0, 0, 6}};
    ew_plan_options opts{EW_ABI_VERSION, precision, method, 3, 2, {12, 12, 12}, 4, 2};
    ew_plan *       cp = nullptr, *gp = nullptr;
    ew_workspace *  cw = nullptr, *gw = nullptr;
    ew_context*     context   = nullptr;
    const double    dipole[3] = {.7, .3, 0};
    OK(ew_multipole_context_create(precision, dipole, 216, 1, &context));
    OK(ew_plan_create(&cell, &opts, ck, 2, cpu, &cp));
    OK(ew_plan_create(&cell, &opts, gk, 2, gpu, &gp));
    OK(ew_workspace_create(cp, cpu, &cw));
    OK(ew_workspace_create(gp, gpu, &gw));
    R  p[6] = {0, 0, 0, R{1.2}, R{.7}, 0}, s[6] = {R{.7}, 0, 0, 0, R{.3}, 0}, f[6], g[18], df[6],
       dg[18];
    R *dp = nullptr, *ds = nullptr, *dy = nullptr, *dz = nullptr;
    CUDA_OK(cudaMalloc(&dp, sizeof p));
    CUDA_OK(cudaMalloc(&ds, sizeof s));
    CUDA_OK(cudaMalloc(&dy, sizeof f));
    CUDA_OK(cudaMalloc(&dz, sizeof g));
    CUDA_OK(cudaMemcpyAsync(dp, p, sizeof p, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(ds, s, sizeof s, cudaMemcpyHostToDevice, stream));
    const size_t    vshape[2] = {2, 3}, gshape[3] = {2, 3, 3};
    const ptrdiff_t vs[2] = {3 * sizeof(R), sizeof(R)},
                    gs[3] = {9 * sizeof(R), 3 * sizeof(R), sizeof(R)};
    const auto      view  = [&](void* data, bool device, bool gradient = false)
    {
        return ew_tensor_view{data,
                              precision,
                              gradient ? 3u : 2u,
                              gradient ? gshape : vshape,
                              gradient ? gs : vs,
                              device ? EW_DEVICE_MEMORY : EW_HOST_MEMORY,
                              device ? 0 : -1};
    };
    ew_tensor_view         hp = view(p, false), hs = view(s, false), pv = view(dp, true),
                           sv    = view(ds, true);
    ew_output              co[2] = {{view(f, false), context}, {view(g, false, true), context}},
                           go[2] = {{view(dy, true), context}, {view(dz, true, true), context}};
    const ew_neighbor_view all{EW_ALL_PAIRS,
                               2,
                               nullptr,
                               0,
                               nullptr,
                               0,
                               nullptr,
                               0,
                               nullptr,
                               0,
                               precision,
                               EW_HOST_MEMORY,
                               -1};
    // External image-aware CSR rows exercise the same kernel path on CUDA.
    constexpr std::size_t translation_count = 27;
    constexpr std::size_t image_count       = 2 * translation_count * 2;
    size_t                offsets[3]        = {0, image_count / 2, image_count};
    std::size_t           sources[image_count], image_indices[image_count];
    R                     translations[translation_count * 3];
    std::size_t           translation = 0;
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k)
            {
                translations[3 * translation + 0] = R{6} * static_cast<R>(i);
                translations[3 * translation + 1] = R{6} * static_cast<R>(j);
                translations[3 * translation + 2] = R{6} * static_cast<R>(k);
                ++translation;
            }
    std::size_t image = 0;
    for (std::size_t target = 0; target < 2; ++target)
        for (std::size_t source = 0; source < 2; ++source)
        {
            for (translation = 0; translation < translation_count; ++translation)
            {
                sources[image]       = source;
                image_indices[image] = translation;
                ++image;
            }
        }
    size_t* device_offsets = nullptr;
    size_t *device_sources = nullptr, *device_image_indices = nullptr;
    R*      device_translations = nullptr;
    CUDA_OK(cudaMalloc(&device_offsets, sizeof offsets));
    CUDA_OK(cudaMalloc(&device_sources, sizeof sources));
    CUDA_OK(cudaMalloc(&device_image_indices, sizeof image_indices));
    CUDA_OK(cudaMalloc(&device_translations, sizeof translations));
    CUDA_OK(
        cudaMemcpyAsync(device_offsets, offsets, sizeof offsets, cudaMemcpyHostToDevice, stream));
    CUDA_OK(
        cudaMemcpyAsync(device_sources, sources, sizeof sources, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(
        device_image_indices, image_indices, sizeof image_indices, cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(
        device_translations, translations, sizeof translations, cudaMemcpyHostToDevice, stream));
    const ew_neighbor_view csr{EW_CSR_IMAGE_NEIGHBORS,
                               2,
                               device_offsets,
                               static_cast<ptrdiff_t>(sizeof(std::size_t)),
                               device_sources,
                               static_cast<ptrdiff_t>(sizeof(std::size_t)),
                               device_image_indices,
                               static_cast<ptrdiff_t>(sizeof(std::size_t)),
                               device_translations,
                               translation_count,
                               precision,
                               EW_DEVICE_MEMORY,
                               0};
    for (ew_stage stage :
         {EW_COMPLETE, EW_REAL_SPACE, EW_RECIPROCAL_SPACE, EW_SELF_CORRECTION, EW_ZERO_MODE})
    {
        OK(ew_evaluate(cp, stage, &hp, &hs, co, 2, &all, cw, cpu, EW_OVERWRITE));
        OK(ew_evaluate(gp, stage, &pv, &sv, go, 2, &csr, gw, gpu, EW_OVERWRITE));
        CUDA_OK(cudaMemcpyAsync(df, dy, sizeof f, cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(dg, dz, sizeof g, cudaMemcpyDeviceToHost, stream));
        OK(ew_executor_synchronize(gpu));
        const double tolerance = std::is_same_v<R, float> ? 3e-5 : 3e-12;
        for (size_t i = 0; i < 6; ++i) REQUIRE_C(std::abs(df[i] - f[i]) < tolerance);
        for (size_t i = 0; i < 18; ++i) REQUIRE_C(std::abs(dg[i] - g[i]) < tolerance);
    }
    if (method == EW_PME)
    {
        ew_reciprocal_strain *          cr = nullptr, *gr = nullptr;
        ew_reciprocal_strain_workspace *cs = nullptr, *gscratch = nullptr;
        OK(ew_reciprocal_strain_create(&cell, &opts, ck[0], nullptr, cpu, &cr));
        OK(ew_reciprocal_strain_create(&cell, &opts, gk[0], nullptr, gpu, &gr));
        OK(ew_reciprocal_strain_workspace_create(cr, cpu, &cs));
        OK(ew_reciprocal_strain_workspace_create(gr, gpu, &gscratch));
        OK(ew_plan_assign_source_spectrum(cp, &hp, &hs, cw, cpu));
        OK(ew_plan_assign_source_spectrum(gp, &pv, &sv, gw, gpu));
        R                    expected[9], actual[9];
        const size_t         shape[2]   = {3, 3};
        const ptrdiff_t      strides[2] = {3 * sizeof(R), sizeof(R)};
        const ew_tensor_view host_result{
            expected, precision, 2, shape, strides, EW_HOST_MEMORY, -1};
        const ew_tensor_view device_result{dz, precision, 2, shape, strides, EW_DEVICE_MEMORY, 0};
        OK(ew_reciprocal_strain_evaluate(cr, cp, cw, cp, cw, &host_result, cs, cpu));
        OK(ew_reciprocal_strain_evaluate(gr, gp, gw, gp, gw, &device_result, gscratch, gpu));
        CUDA_OK(cudaMemcpyAsync(actual, dz, sizeof actual, cudaMemcpyDeviceToHost, stream));
        OK(ew_executor_synchronize(gpu));
        const double tolerance = std::is_same_v<R, float> ? 3e-5 : 3e-12;
        for (size_t i = 0; i < 9; ++i) REQUIRE_C(std::abs(actual[i] - expected[i]) < tolerance);
        ew_reciprocal_strain_workspace_destroy(cs);
        ew_reciprocal_strain_workspace_destroy(gscratch);
        ew_reciprocal_strain_destroy(cr);
        ew_reciprocal_strain_destroy(gr);
    }
    const Cartesian<R>                                       native_kernel(R(.8));
    const libewald::SpatialDerivativeBundle<Cartesian<R>, 1> bundle(native_kernel);
    libewald::MultipoleZeroModeContext<R>                    boundary{};
    boundary.volume                = R(216);
    boundary.external_permittivity = R(1);
    boundary.total_dipole(0)       = R(.7);
    boundary.total_dipole(1)       = R(.3);
    cartesian_device_calls<R><<<1, 1, 0, stream>>>(bundle, boundary, dz);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpyAsync(dg, dz, sizeof dg, cudaMemcpyDeviceToHost, stream));
    OK(ew_executor_synchronize(gpu));
    const auto   expected_bundle = kernel_test::zero_mode(bundle, boundary);
    const auto   expected_strain = kernel_test::zero_mode_strain(native_kernel, boundary, 0, 0);
    const auto   expected_field  = kernel_test::zero_mode(native_kernel, boundary);
    const double tolerance       = std::is_same_v<R, float> ? 3e-5 : 3e-12;
    for (std::size_t i = 0; i < 12; ++i)
        REQUIRE_C(std::abs(dg[i] - expected_bundle.data()[i]) < tolerance);
    for (std::size_t i = 0; i < 3; ++i)
    {
        REQUIRE_C(std::abs(dg[12 + i] - expected_strain.data()[i]) < tolerance);
        REQUIRE_C(std::abs(dg[15 + i] - expected_field.data()[i]) < tolerance);
    }
    CUDA_OK(cudaFree(device_translations));
    CUDA_OK(cudaFree(device_image_indices));
    CUDA_OK(cudaFree(device_sources));
    CUDA_OK(cudaFree(device_offsets));
    ew_workspace_destroy(cw);
    ew_workspace_destroy(gw);
    ew_plan_destroy(cp);
    ew_plan_destroy(gp);
    ew_context_destroy(context);
    for (unsigned d = 0; d < 2; ++d)
    {
        ew_kernel_destroy(ck[d]);
        ew_kernel_destroy(gk[d]);
    }
    ew_executor_destroy(cpu);
    ew_executor_destroy(gpu);
    CUDA_OK(cudaFree(dp));
    CUDA_OK(cudaFree(ds));
    CUDA_OK(cudaFree(dy));
    CUDA_OK(cudaFree(dz));
    CUDA_OK(cudaStreamDestroy(stream));
}
int main()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    run<float>(EW_DIRECT);
    run<double>(EW_DIRECT);
#ifdef LIBEWALD_HAS_FFTW
    run<float>(EW_PME);
    run<double>(EW_PME);
#endif
    std::puts("C API CPU/CUDA agreement passed");
    return 0;
}
