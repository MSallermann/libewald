/** @file prepared_fields.c
 * @brief Runtime field, spatial derivative and cell derivative from a custom C++ kernel.
 * Compile as C; link with custom_kernel_c.cpp and libewald::c_api.
 */
#include <libewald/c/api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* These factories are supplied by the application's compiled kernel module. */
ew_status   example_yukawa_kernel(double, double, unsigned, ew_kernel**);
ew_status   example_yukawa_context(const double[2], double, ew_context**);
static void check(ew_status status)
{
    if (status != EW_OK)
    {
        fprintf(stderr, "libewald: %s\n", ew_last_error());
        exit(1);
    }
}
static ew_tensor_view tensor(void* data, size_t rank, const size_t* shape, const ptrdiff_t* strides)
{
    ew_tensor_view result = {data, EW_FLOAT64, rank, shape, strides, EW_HOST_MEMORY, -1};
    return result;
}
int main(void)
{
    ew_executor*  executor   = NULL;
    ew_plan*      plan       = NULL;
    ew_workspace* work       = NULL;
    ew_context*   context    = NULL;
    ew_kernel*    kernels[3] = {NULL, NULL, NULL};
    check(ew_executor_create(EW_OPENMP, 2, -1, NULL, &executor));
    for (unsigned i = 0; i < 3; i++) check(example_yukawa_kernel(.7, .6, i, &kernels[i]));
    ew_cell         cell    = {{6, 0, 0, 0, 6, 0, 0, 0, 6}};
    ew_plan_options options = {EW_ABI_VERSION, EW_FLOAT64, EW_DIRECT, 7.2, 3.8, {24, 24, 24}, 6, 2};
    const double    total[2] = {.4, .3};
    check(example_yukawa_context(total, 216, &context));
    check(ew_plan_create(&cell, &options, kernels, 3, executor, &plan));
    check(ew_workspace_create(plan, executor, &work));
    double          positions[6] = {.3, .4, 0, 1.1, 0, .7}, sources[4] = {.8, -.3, -.4, .6};
    double          field[4], gradient[12], strain[36];
    const size_t    pshape[2] = {2, 3}, sshape[2] = {2, 2}, gshape[3] = {2, 2, 3},
                    eshape[4] = {2, 2, 3, 3};
    const ptrdiff_t ps[2] = {24, 8}, ss[2] = {16, 8}, gs[3] = {48, 24, 8}, es[4] = {144, 72, 24, 8};
    const ew_tensor_view   p = tensor(positions, 2, pshape, ps), s = tensor(sources, 2, sshape, ss);
    ew_output              outputs[3] = {{tensor(field, 2, sshape, ss), context},
                                         {tensor(gradient, 3, gshape, gs), context},
                                         {tensor(strain, 4, eshape, es), context}};
    const ew_neighbor_view neighbors  = {
        EW_ALL_PAIRS, 2, NULL, 0, NULL, 0, NULL, 0, NULL, 0, EW_FLOAT64, EW_HOST_MEMORY, -1};
    check(ew_evaluate(
        plan, EW_COMPLETE, &p, &s, outputs, 3, &neighbors, work, executor, EW_OVERWRITE));
    printf("Custom tensor field: %.9g %.9g\n", field[0], field[1]);
    printf("Position derivative dF[0]/dx: %.9g\n", gradient[0]);
    printf("Cell derivative dF[0]/d(epsilon_xx): %.9g\n", strain[0]);
    /* The same bindings and workspace are reused when coordinates/sources change. */
    const double analytical = gradient[0], step = 1e-5;
    positions[0] += step;
    check(ew_evaluate(
        plan, EW_COMPLETE, &p, &s, outputs, 3, &neighbors, work, executor, EW_OVERWRITE));
    const double plus = field[0];
    positions[0] -= 2 * step;
    check(ew_evaluate(
        plan, EW_COMPLETE, &p, &s, outputs, 3, &neighbors, work, executor, EW_OVERWRITE));
    const double numerical = (plus - field[0]) / (2 * step);
    positions[0] += step;
    if (fabs(analytical - numerical) > 3e-7)
    {
        fprintf(stderr, "Custom gradient validation failed\n");
        return 1;
    }
#ifdef LIBEWALD_HAS_FFTW
    /* Select PME with the same ordered kernel list and output descriptors. */
    ew_workspace_destroy(work);
    ew_plan_destroy(plan);
    options.method = EW_PME;
    check(ew_plan_create(&cell, &options, kernels, 3, executor, &plan));
    check(ew_workspace_create(plan, executor, &work));
    check(ew_evaluate(
        plan, EW_COMPLETE, &p, &s, outputs, 3, &neighbors, work, executor, EW_OVERWRITE));
    if (fabs(gradient[0] - analytical) > 3e-5)
    {
        fprintf(stderr, "Custom PME gradient validation failed\n");
        return 1;
    }
#endif
    check(ew_executor_synchronize(executor));
    ew_workspace_destroy(work);
    ew_plan_destroy(plan);
    ew_context_destroy(context);
    for (unsigned i = 0; i < 3; i++) ew_kernel_destroy(kernels[i]);
    ew_executor_destroy(executor);
    return 0;
}
