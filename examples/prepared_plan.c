/**
 * @file prepared_plan.c
 * @brief Minimal direct-Ewald evaluation through the public C API.
 *
 * The C workflow mirrors the C++ example: create an executor and kernel,
 * prepare a plan and workspace, then submit borrowed tensor descriptors.
 */

#include <libewald/c/api.h>
#include <libewald/c/kernels/scalar.h>
#include <stdio.h>
#include <stdlib.h>

static void check(ew_status status)
{
    if (status == EW_OK) return;
    fprintf(stderr, "libewald: %s\n", ew_last_error());
    exit(EXIT_FAILURE);
}

static ew_tensor_view view(
    void* data, ew_scalar_type scalar, size_t rank, const size_t* shape, const ptrdiff_t* strides)
{
    return (ew_tensor_view){data, scalar, rank, shape, strides, EW_HOST_MEMORY, -1};
}

int main(void)
{
    ew_executor*  executor  = NULL;
    ew_kernel*    kernel    = NULL;
    ew_plan*      plan      = NULL;
    ew_workspace* workspace = NULL;

    const ew_cell         cell    = {{6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 6.0}};
    const ew_plan_options options = {
        EW_ABI_VERSION, EW_FLOAT64, EW_DIRECT, 4.0, 5.0, {0, 0, 0}, 4, 1};
    double               positions[2][3]     = {{1.0, 1.0, 1.0}, {3.0, 2.0, 2.0}};
    double               charges[2]          = {1.0, -1.0};
    double               potential[2]        = {0.0, 0.0};
    const size_t         position_shape[2]   = {2, 3};
    const size_t         scalar_shape[1]     = {2};
    const ptrdiff_t      position_strides[2] = {3 * (ptrdiff_t)sizeof(double),
                                                (ptrdiff_t)sizeof(double)};
    const ptrdiff_t      scalar_strides[1]   = {(ptrdiff_t)sizeof(double)};
    const ew_tensor_view position_view =
        view(positions, EW_FLOAT64, 2, position_shape, position_strides);
    const ew_tensor_view source_view = view(charges, EW_FLOAT64, 1, scalar_shape, scalar_strides);
    const ew_tensor_view output_view = view(potential, EW_FLOAT64, 1, scalar_shape, scalar_strides);
    const ew_output      output      = {output_view, NULL};
    const ew_neighbor_view neighbors = {
        EW_ALL_PAIRS, 2, NULL, 0, NULL, 0, NULL, 0, NULL, 0, EW_FLOAT64, EW_HOST_MEMORY, -1};

    check(ew_executor_create(EW_OPENMP, 2, -1, NULL, &executor));
    const ew_coulomb_kernel_options kernel_options = {EW_ABI_VERSION,
                                                      sizeof(ew_coulomb_kernel_options),
                                                      0.8,
                                                      EW_FLOAT64,
                                                      EW_OPENMP,
                                                      EW_KERNEL_DEFAULT};
    check(ew_coulomb_create(&kernel_options, &kernel));
    check(ew_plan_create(&cell, &options, &kernel, 1, executor, &plan));
    check(ew_workspace_create(plan, executor, &workspace));
    check(ew_evaluate(plan,
                      EW_COMPLETE,
                      &position_view,
                      &source_view,
                      &output,
                      1,
                      &neighbors,
                      workspace,
                      executor,
                      EW_OVERWRITE));
    check(ew_executor_synchronize(executor));

    printf("Potential: %.9g, %.9g\n", potential[0], potential[1]);
    ew_workspace_destroy(workspace);
    ew_plan_destroy(plan);
    ew_kernel_destroy(kernel);
    ew_executor_destroy(executor);
    return EXIT_SUCCESS;
}
