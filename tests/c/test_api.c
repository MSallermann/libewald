/* This file is compiled as C, including the public and extension ABI headers. */
#include <libewald/c/api.h>
#include <libewald/c/kernels/multipole.h>
#include <libewald/c/kernels/scalar.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER
#define LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER 4
#endif
#ifndef LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER
#define LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER 1
#endif
#define CHECK(x)                                                                          \
    do                                                                                    \
    {                                                                                     \
        if (!(x))                                                                         \
        {                                                                                 \
            fprintf(stderr, "%s:%d: %s (%s)\n", __FILE__, __LINE__, #x, ew_last_error()); \
            exit(1);                                                                      \
        }                                                                                 \
    } while (0)
#define OK(x) CHECK((x) == EW_OK)

static ew_tensor_view view(void* p, size_t rank, const size_t* shape, const ptrdiff_t* strides)
{
    ew_tensor_view v = {p, EW_FLOAT64, rank, shape, strides, EW_HOST_MEMORY, -1};
    return v;
}
static void run(ew_method               method,
                ew_fft_transform        transform,
                ew_mesh_differentiation differentiation)
{
    ew_executor*  e    = NULL;
    ew_kernel*    k[2] = {NULL, NULL};
    ew_context*   c    = NULL;
    ew_plan*      plan = NULL;
    ew_workspace* w    = NULL;
    OK(ew_executor_create(EW_OPENMP, 2, -1, NULL, &e));
    OK(ew_cartesian_multipole_create(
        &(ew_multipole_kernel_options){EW_ABI_VERSION,
                                       sizeof(ew_multipole_kernel_options),
                                       .8,
                                       1,
                                       1,
                                       EW_FLOAT64,
                                       EW_OPENMP,
                                       EW_KERNEL_DEFAULT},
        &k[0]));
    OK(ew_cartesian_multipole_create(
        &(ew_multipole_kernel_options){EW_ABI_VERSION,
                                       sizeof(ew_multipole_kernel_options),
                                       .8,
                                       1,
                                       2,
                                       EW_FLOAT64,
                                       EW_OPENMP,
                                       EW_KERNEL_DEFAULT},
        &k[1]));
    ew_kernel_capabilities caps;
    OK(ew_kernel_get_capabilities(k[1], &caps));
    CHECK(caps.minimum_mesh_weight_spline_order == 4 && caps.maximum_spline_order == 8);
    CHECK(ew_kernel_get_capabilities(NULL, &caps) == EW_INVALID_ARGUMENT);
    CHECK(ew_kernel_get_capabilities(k[1], NULL) == EW_INVALID_ARGUMENT);
    const double dipole[3] = {.7, .3, 0};
    OK(ew_multipole_context_create(EW_FLOAT64, dipole, 216, 1, &c));
    const ew_cell   cell = {{6, 0, 0, 0, 6, 0, 0, 0, 6}};
    ew_plan_options opts = {EW_ABI_VERSION, EW_FLOAT64, method, 3, 2, {12, 12, 12}, 4, 2};
    opts.transform       = transform;
    opts.differentiation = differentiation;
    OK(ew_plan_create(&cell, &opts, k, 2, e, &plan));
    ew_kernel_destroy(k[0]);
    ew_kernel_destroy(k[1]); /* The plan retains the implementations. */
    OK(ew_workspace_create(plan, e, &w));
    double       p[6] = {0, 0, 0, 1.2, .7, 0}, s[6] = {.7, 0, 0, 0, .3, 0}, f[6] = {0}, g[18] = {0},
                 reference[6], gradient[18];
    const size_t vector_shape[2] = {2, 3}, gradient_shape[3] = {2, 3, 3};
    const ptrdiff_t vector_stride[2]   = {3 * sizeof(double), sizeof(double)},
                    gradient_stride[3] = {9 * sizeof(double), 3 * sizeof(double), sizeof(double)};
    ew_tensor_view  pv                 = view(p, 2, vector_shape, vector_stride),
                    sv                 = view(s, 2, vector_shape, vector_stride);
    ew_output       out[2]             = {{view(f, 2, vector_shape, vector_stride), c},
                                          {view(g, 3, gradient_shape, gradient_stride), c}};
    const ew_neighbor_view all         = {
        EW_ALL_PAIRS, 2, NULL, 0, NULL, 0, NULL, 0, NULL, 0, EW_FLOAT64, EW_HOST_MEMORY, -1};
    OK(ew_evaluate(plan, EW_COMPLETE, &pv, &sv, out, 2, &all, w, e, EW_OVERWRITE));
    memcpy(reference, f, sizeof f);
    memcpy(gradient, g, sizeof g);
    /* Translation precision is checked before any field or FFT output is written. */
    const size_t           bad_offsets[] = {0, 1, 2}, bad_sources[] = {1, 0}, bad_images[] = {0, 0};
    const float            bad_translations[3] = {0};
    const ew_neighbor_view bad_neighbors       = {EW_CSR_IMAGE_NEIGHBORS,
                                                  2,
                                                  bad_offsets,
                                                  sizeof(size_t),
                                                  bad_sources,
                                                  sizeof(size_t),
                                                  bad_images,
                                                  sizeof(size_t),
                                                  bad_translations,
                                                  1,
                                                  EW_FLOAT32,
                                                  EW_HOST_MEMORY,
                                                  -1,
                                                  NULL};
    CHECK(ew_evaluate(plan, EW_COMPLETE, &pv, &sv, out, 2, &bad_neighbors, w, e, EW_OVERWRITE) ==
          EW_INVALID_ARGUMENT);
    CHECK(memcmp(reference, f, sizeof f) == 0);
    CHECK(memcmp(gradient, g, sizeof g) == 0);
    CHECK(isfinite(f[0]) && fabs(f[0]) > 1e-8);
    OK(ew_evaluate(plan, EW_REAL_SPACE, &pv, &sv, out, 2, &all, w, e, EW_OVERWRITE));
    for (ew_stage stage = EW_RECIPROCAL_SPACE; stage <= EW_ZERO_MODE; stage++)
        OK(ew_evaluate(plan, stage, &pv, &sv, out, 2, NULL, w, e, EW_ADD));
    for (size_t i = 0; i < 6; i++) CHECK(fabs(f[i] - reference[i]) < 2e-12);
    for (size_t i = 0; i < 18; i++) CHECK(fabs(g[i] - gradient[i]) < 2e-12);
    /* A bad later binding must not partially overwrite the first output. */
    f[0]           = 123;
    out[1].context = NULL;
    CHECK(ew_evaluate(plan, EW_COMPLETE, &pv, &sv, out, 2, &all, w, e, EW_OVERWRITE) ==
          EW_INVALID_ARGUMENT);
    CHECK(f[0] == 123);
    out[1].context           = c;
    out[1].field.scalar_type = EW_FLOAT32;
    CHECK(ew_evaluate(plan, EW_COMPLETE, &pv, &sv, out, 2, &all, w, e, EW_OVERWRITE) ==
          EW_INVALID_ARGUMENT);
    CHECK(f[0] == 123);
    out[1].field.scalar_type = EW_FLOAT64;
    /* Reverse both source/position particle axes with negative byte strides. */
    const ptrdiff_t reverse[2] = {-3 * (ptrdiff_t)sizeof(double), sizeof(double)};
    pv.data                    = p + 3;
    pv.strides                 = reverse;
    sv.data                    = s + 3;
    sv.strides                 = reverse;
    OK(ew_evaluate(plan, EW_COMPLETE, &pv, &sv, out, 2, &all, w, e, EW_OVERWRITE));
    for (size_t i = 0; i < 3; i++) CHECK(fabs(f[i] - reference[i + 3]) < 2e-12);
    /* Refreshing a selected workspace preserves evaluation in every PME mode. */
    OK(ew_plan_update_cell_with_workspace(plan, &cell, w, e));
    OK(ew_evaluate(plan, EW_COMPLETE, &pv, &sv, out, 2, &all, w, e, EW_OVERWRITE));
    for (size_t i = 0; i < 3; i++) CHECK(fabs(f[i] - reference[i + 3]) < 2e-12);
    CHECK(ew_plan_update_cell_with_workspace(plan, &cell, NULL, e) == EW_INVALID_ARGUMENT);
    /* A cell update rejects the old workspace before writing. */
    OK(ew_plan_update_cell(plan, &cell, e));
    f[0] = 123;
    CHECK(ew_evaluate(plan, EW_COMPLETE, &pv, &sv, out, 2, &all, w, e, EW_OVERWRITE) ==
          EW_INVALID_ARGUMENT);
    CHECK(f[0] == 123);
    ew_workspace_destroy(w);
    OK(ew_workspace_create(plan, e, &w));
    OK(ew_evaluate(plan, EW_COMPLETE, &pv, &sv, out, 2, &all, w, e, EW_OVERWRITE));
    OK(ew_executor_synchronize(e));
    ew_plan_destroy(plan);
    ew_workspace_destroy(w);
    ew_context_destroy(c);
    ew_executor_destroy(e);
}
/* Compressed kernels pack the field axes as well as their sources. */
static void check_packed_result_shapes(void)
{
    ew_status (*factories[])(const ew_multipole_kernel_options*, ew_kernel**) = {
        ew_symmetric_multipole_create, ew_tesseral_multipole_create};
    for (unsigned order = 0; order <= (LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER > 0 ? 1U : 0U);
         ++order)
        for (size_t i = 0; i < 2; ++i)
        {
            ew_multipole_kernel_options options = {EW_ABI_VERSION,
                                                   sizeof(ew_multipole_kernel_options),
                                                   .8,
                                                   0,
                                                   order,
                                                   EW_FLOAT64,
                                                   EW_OPENMP,
                                                   EW_KERNEL_DEFAULT};
            ew_kernel*                  kernel  = NULL;
            ew_kernel*                  bundle  = NULL;
            ew_kernel_info              info;
            OK(factories[i](&options, &kernel));
            OK(ew_kernel_get_info(kernel, &info));
            const size_t count = (order + 1) * (order + 2) / 2;
            CHECK(info.result_rank == (order ? 1 : 0) &&
                  (order == 0 || info.result_shape[0] == count));
            OK(ew_kernel_spatial_derivative_bundle_create(kernel, order, &bundle));
            OK(ew_kernel_get_info(bundle, &info));
            CHECK(info.result_rank == 1 && info.result_shape[0] == (order ? 9 : 1));
            ew_kernel_destroy(bundle);
            ew_kernel_destroy(kernel);
            options.flags = EW_KERNEL_ELECTRIC_FIELD;
            if (order == 0)
                CHECK(factories[i](&options, &kernel) == EW_INVALID_ARGUMENT);
            else
            {
                OK(factories[i](&options, &kernel));
                OK(ew_kernel_get_info(kernel, &info));
                CHECK(info.result_rank == 1 && info.result_shape[0] == count);
                ew_kernel_destroy(kernel);
            }
            options.flags = EW_KERNEL_STRAIN;
            OK(factories[i](&options, &kernel));
            OK(ew_kernel_get_info(kernel, &info));
            CHECK(info.result_rank == (order ? 3 : 2));
            if (order) CHECK(info.result_shape[0] == count);
            CHECK(info.result_shape[info.result_rank - 2] == 3 &&
                  info.result_shape[info.result_rank - 1] == 3);
            ew_kernel_destroy(kernel);
        }
}

static void reciprocal_reduction(void)
{
    ew_executor* e = NULL;
    OK(ew_executor_create(EW_OPENMP, 2, -1, NULL, &e));
    ew_kernel *               kernel = NULL, *strain = NULL;
    ew_coulomb_kernel_options ko = {
        EW_ABI_VERSION, sizeof(ko), .8, EW_FLOAT64, EW_OPENMP, EW_KERNEL_DEFAULT};
    OK(ew_coulomb_create(&ko, &kernel));
    ko.flags = EW_KERNEL_STRAIN;
    OK(ew_coulomb_create(&ko, &strain));
    ew_cell         cell    = {{6, 0, 0, 0, 6, 0, 0, 0, 6}};
    ew_plan_options options = {EW_ABI_VERSION, EW_FLOAT64, EW_PME, 2, 2.5, {12, 12, 12}, 6, 1};
    ew_plan*        plan    = NULL;
    ew_workspace*   work    = NULL;
    OK(ew_plan_create(&cell, &options, &strain, 1, e, &plan));
    OK(ew_workspace_create(plan, e, &work));
    ew_reciprocal_strain*           reduction = NULL;
    ew_reciprocal_strain_workspace* scratch   = NULL;
    OK(ew_reciprocal_strain_create(&cell, &options, kernel, NULL, e, &reduction));
    OK(ew_reciprocal_strain_workspace_create(reduction, e, &scratch));
    double          positions[6] = {.2, .3, .4, 1.2, 1.3, 1.4};
    double          charges[2]   = {1, -1}, fields[18], result[9];
    const size_t    ps[2] = {2, 3}, ss[1] = {2}, fs[3] = {2, 3, 3}, rs[2] = {3, 3};
    const ptrdiff_t pt[2] = {24, 8}, st[1] = {8}, ft[3] = {72, 24, 8}, rt[2] = {24, 8};
    ew_tensor_view  p     = {positions, EW_FLOAT64, 2, ps, pt, EW_HOST_MEMORY, -1};
    ew_tensor_view  s     = {charges, EW_FLOAT64, 1, ss, st, EW_HOST_MEMORY, -1};
    ew_output       field = {{fields, EW_FLOAT64, 3, fs, ft, EW_HOST_MEMORY, -1}, NULL};
    ew_tensor_view  out   = {result, EW_FLOAT64, 2, rs, rt, EW_HOST_MEMORY, -1};
    CHECK(ew_reciprocal_strain_evaluate(reduction, plan, work, plan, work, &out, scratch, e) ==
          EW_INVALID_ARGUMENT);
    OK(ew_evaluate(plan, EW_RECIPROCAL_SPACE, &p, &s, &field, 1, NULL, work, e, EW_OVERWRITE));
    OK(ew_reciprocal_strain_evaluate(reduction, plan, work, plan, work, &out, scratch, e));
    for (size_t i = 0; i < 9; ++i) CHECK(fabs(result[i] - (fields[i] - fields[9 + i])) < 2e-13);
    OK(ew_plan_assign_source_spectrum(plan, &p, &s, work, e));
    OK(ew_reciprocal_strain_evaluate(reduction, plan, work, plan, work, &out, scratch, e));
    for (size_t i = 0; i < 9; ++i) CHECK(fabs(result[i] - (fields[i] - fields[9 + i])) < 2e-13);
    OK(ew_plan_update_cell_with_workspace(plan, &cell, work, e));
    CHECK(ew_reciprocal_strain_evaluate(reduction, plan, work, plan, work, &out, scratch, e) ==
          EW_INVALID_ARGUMENT);
    OK(ew_plan_assign_source_spectrum(plan, &p, &s, work, e));
    OK(ew_reciprocal_strain_evaluate(reduction, plan, work, plan, work, &out, scratch, e));
    for (size_t i = 0; i < 9; ++i) CHECK(fabs(result[i] - (fields[i] - fields[9 + i])) < 2e-13);
    /* The reduction retains its kernel; scratch can outlive the preparation. */
    ew_kernel_destroy(kernel);
    ew_reciprocal_strain_destroy(reduction);
    ew_reciprocal_strain_workspace_destroy(scratch);
    ew_workspace_destroy(work);
    ew_plan_destroy(plan);
    ew_kernel_destroy(strain);
    ew_executor_destroy(e);
}

int main(void)
{
    CHECK(ew_abi_version() == EW_ABI_VERSION);
    CHECK(ew_spatial_derivative_channel_count(SIZE_MAX) == 0);
    size_t overflow_index[3] = {0, SIZE_MAX, 0}, untouched_channel = 123;
    CHECK(ew_spatial_derivative_channel(SIZE_MAX, overflow_index, &untouched_channel) ==
          EW_INVALID_ARGUMENT);
    CHECK(untouched_channel == 123);
    check_packed_result_shapes();
    run(EW_DIRECT, EW_FFT_COMPLEX, EW_DIFFERENTIATION_SPECTRAL);
#ifdef LIBEWALD_HAS_FFTW
    for (ew_fft_transform transform = EW_FFT_COMPLEX; transform <= EW_FFT_REAL; ++transform)
        for (ew_mesh_differentiation mode = EW_DIFFERENTIATION_SPECTRAL;
             mode <= EW_DIFFERENTIATION_MESH_WEIGHTS;
             ++mode)
            run(EW_PME, transform, mode);
#endif
    ew_kernel* invalid = NULL;
    CHECK(ew_yukawa_create(&(ew_yukawa_kernel_options){EW_ABI_VERSION,
                                                       sizeof(ew_yukawa_kernel_options),
                                                       .7,
                                                       -1,
                                                       EW_FLOAT64,
                                                       EW_OPENMP,
                                                       EW_KERNEL_DEFAULT},
                           &invalid) == EW_INVALID_ARGUMENT);
    CHECK(invalid == NULL);
    ew_kernel*     compressed = NULL;
    ew_kernel_info info;
    const unsigned compressed_order = LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER;
    OK(ew_symmetric_multipole_create(
        &(ew_multipole_kernel_options){EW_ABI_VERSION,
                                       sizeof(ew_multipole_kernel_options),
                                       .8,
                                       compressed_order,
                                       1,
                                       EW_FLOAT64,
                                       EW_OPENMP,
                                       EW_KERNEL_DEFAULT},
        &compressed));
    OK(ew_kernel_get_info(compressed, &info));
    if (compressed_order == 0)
        CHECK(info.source_rank == 0);
    else
        CHECK(info.source_rank == 1 &&
              info.source_shape[0] == (compressed_order + 1) * (compressed_order + 2) / 2);
    ew_kernel_destroy(compressed);
    ew_kernel*     derivative_kernel = NULL;
    const unsigned derivative_order  = LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER;
    OK(ew_cartesian_multipole_create(
        &(ew_multipole_kernel_options){EW_ABI_VERSION,
                                       sizeof(ew_multipole_kernel_options),
                                       .8,
                                       0,
                                       derivative_order,
                                       EW_FLOAT64,
                                       EW_OPENMP,
                                       EW_KERNEL_DEFAULT},
        &derivative_kernel));
    OK(ew_kernel_get_info(derivative_kernel, &info));
    CHECK(info.source_rank == 0 && info.result_rank == derivative_order);
    ew_kernel_destroy(derivative_kernel);
    ew_kernel* bundle = NULL;
    ew_kernel* base   = NULL;
    OK(ew_cartesian_multipole_create(
        &(ew_multipole_kernel_options){EW_ABI_VERSION,
                                       sizeof(ew_multipole_kernel_options),
                                       .8,
                                       0,
                                       1,
                                       EW_FLOAT64,
                                       EW_OPENMP,
                                       EW_KERNEL_DEFAULT},
        &base));
    OK(ew_kernel_spatial_derivative_bundle_create(base, 1, &bundle));
    OK(ew_kernel_get_info(bundle, &info));
    CHECK(info.source_rank == 0 && info.result_rank == 2 && info.result_shape[0] == 3 &&
          info.result_shape[1] == ew_spatial_derivative_channel_count(1));
    size_t index[3] = {1, 0, 0};
    size_t channel  = SIZE_MAX;
    OK(ew_spatial_derivative_channel(1, index, &channel));
    CHECK(channel == 1);
    ew_kernel_destroy(bundle);
    ew_kernel_destroy(base);
#if LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER >= 2
    base   = NULL;
    bundle = NULL;
    OK(ew_cartesian_multipole_create(
        &(ew_multipole_kernel_options){EW_ABI_VERSION,
                                       sizeof(ew_multipole_kernel_options),
                                       .8,
                                       0,
                                       1,
                                       EW_FLOAT64,
                                       EW_OPENMP,
                                       EW_KERNEL_DEFAULT},
        &base));
    OK(ew_kernel_spatial_derivative_bundle_create(base, 2, &bundle));
    OK(ew_kernel_get_info(bundle, &info));
    CHECK(info.result_rank == 2 && info.result_shape[0] == 3 && info.result_shape[1] == 10);
    ew_kernel_destroy(bundle);
    ew_kernel_destroy(base);
#endif
    ew_kernel* scalar             = NULL;
    ew_kernel* unsupported_bundle = NULL;
    OK(ew_coulomb_create(&(ew_coulomb_kernel_options){EW_ABI_VERSION,
                                                      sizeof(ew_coulomb_kernel_options),
                                                      .8,
                                                      EW_FLOAT64,
                                                      EW_OPENMP,
                                                      EW_KERNEL_DEFAULT},
                         &scalar));
    CHECK(ew_kernel_spatial_derivative_bundle_create(scalar, 1, &unsupported_bundle) ==
          EW_UNSUPPORTED);
    CHECK(unsupported_bundle == NULL);
    ew_kernel_destroy(scalar);
    derivative_kernel = NULL;
    compressed        = NULL;
    OK(ew_tesseral_multipole_create(
        &(ew_multipole_kernel_options){EW_ABI_VERSION,
                                       sizeof(ew_multipole_kernel_options),
                                       .8,
                                       compressed_order,
                                       1,
                                       EW_FLOAT64,
                                       EW_OPENMP,
                                       EW_KERNEL_DEFAULT},
        &compressed));
    OK(ew_kernel_get_info(compressed, &info));
    if (compressed_order == 0)
        CHECK(info.source_rank == 0);
    else
        CHECK(info.source_rank == 1 && info.source_shape[0] == 2 * compressed_order + 1);
    ew_kernel_destroy(compressed);
#ifdef LIBEWALD_HAS_FFTW
    reciprocal_reduction();
#endif
    puts("C API stages, strides, ownership and validation passed");
    return 0;
}
