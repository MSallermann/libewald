/** @file dipole_observables.c
 * @brief Mixed charge/dipole energy, force, torque, source gradient and virial.
 * Two prepared lists share Fourier work within each source shape. Contractions
 * are application code; libewald returns fields and their analytical derivatives.
 */
#include <libewald/c/api.h>
#include <libewald/c/kernels/multipole.h>
#include <libewald/c/kernels/scalar.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OK(call)                                      \
    do                                                \
    {                                                 \
        if ((call) != EW_OK)                          \
        {                                             \
            fprintf(stderr, "%s\n", ew_last_error()); \
            exit(1);                                  \
        }                                             \
    } while (0)

static const ew_cell CELL            = {{6.1, .4, 0, 0, 6.4, .3, 0, 0, 6.7}};
static const double  POSITIONS[2][3] = {{.25, .10, .15}, {1.35, 1.20, .6}};
static const double  DIPOLES[2][3]   = {{1, .2, -.4}, {-.3, .8, .5}};
static const double  CHARGES[2]      = {1, -1};

/* Metadata lives beside the borrowed output arrays. Shapes include particles;
 * byte strides allow sliced or externally owned storage as well. */
static const size_t    SHAPE[4]      = {2, 3, 3, 3};
static const ptrdiff_t STRIDES[4][4] = {
    {8, 0, 0, 0}, {24, 8, 0, 0}, {72, 24, 8, 0}, {216, 72, 24, 8}};
static ew_tensor_view view(const void* data, size_t rank)
{
    const ew_tensor_view result = {
        (void*)data, EW_FLOAT64, rank, SHAPE, STRIDES[rank - 1], EW_HOST_MEMORY, -1};
    return result;
}
static void close_enough(double actual, double expected, double tolerance, const char* label)
{
    if (!isfinite(actual) || !isfinite(expected) || fabs(actual - expected) > tolerance)
    {
        fprintf(stderr, "%s: %.12e versus %.12e\n", label, actual, expected);
        exit(1);
    }
}
static double volume(const ew_cell* cell)
{
    const double* a = cell->lattice;
    return fabs(a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                a[2] * (a[3] * a[7] - a[4] * a[6]));
}

typedef struct
{
    ew_executor*  executor;
    ew_plan *     charge_plan, *dipole_plan;
    ew_workspace *charge_workspace, *dipole_workspace;
    ew_context *  charge_context, *dipole_context;
    ew_cell       cell;
    double        permittivity;
    double        potential[2], charge_field[2][3], dipole_field[2][3];
    double        charge_gradient[2][3][3], dipole_gradient[2][3][3];
    double        potential_strain[2][3][3], charge_strain[2][3][3][3], dipole_strain[2][3][3][3];
    ew_output     charge_outputs[5], dipole_outputs[3];
} Evaluation;

typedef struct
{
    double energy[3]; /* qq, q-mu, mu-mu: cross contribution counts once. */
    double virial[3][3][3];
    double force[2][3], torque[2][3], source_gradient[2][3];
} Observables;

static void prepare(Evaluation* e, ew_method method)
{
    memset(e, 0, sizeof(*e));
    e->cell         = CELL;
    e->permittivity = INFINITY;
    OK(ew_executor_create(EW_OPENMP, 2, -1, NULL, &e->executor));
    ew_kernel *q[5] = {0}, *m[3] = {0};
    OK(ew_coulomb_create(&(ew_coulomb_kernel_options){EW_ABI_VERSION,
                                                      sizeof(ew_coulomb_kernel_options),
                                                      .8,
                                                      EW_FLOAT64,
                                                      EW_OPENMP,
                                                      EW_KERNEL_DEFAULT},
                         &q[0]));
    OK(ew_cartesian_multipole_create(
        &(ew_multipole_kernel_options){EW_ABI_VERSION,
                                       sizeof(ew_multipole_kernel_options),
                                       .8,
                                       0,
                                       1,
                                       EW_FLOAT64,
                                       EW_OPENMP,
                                       EW_KERNEL_DEFAULT},
        &q[1]));
    OK(ew_cartesian_multipole_create(
        &(ew_multipole_kernel_options){EW_ABI_VERSION,
                                       sizeof(ew_multipole_kernel_options),
                                       .8,
                                       0,
                                       2,
                                       EW_FLOAT64,
                                       EW_OPENMP,
                                       EW_KERNEL_DEFAULT},
        &q[2]));
    OK(ew_coulomb_create(&(ew_coulomb_kernel_options){EW_ABI_VERSION,
                                                      sizeof(ew_coulomb_kernel_options),
                                                      .8,
                                                      EW_FLOAT64,
                                                      EW_OPENMP,
                                                      EW_KERNEL_STRAIN},
                         &q[3]));
    OK(ew_cartesian_multipole_create(
        &(ew_multipole_kernel_options){EW_ABI_VERSION,
                                       sizeof(ew_multipole_kernel_options),
                                       .8,
                                       0,
                                       1,
                                       EW_FLOAT64,
                                       EW_OPENMP,
                                       EW_KERNEL_STRAIN},
        &q[4]));
    OK(ew_cartesian_multipole_create(
        &(ew_multipole_kernel_options){EW_ABI_VERSION,
                                       sizeof(ew_multipole_kernel_options),
                                       .8,
                                       1,
                                       1,
                                       EW_FLOAT64,
                                       EW_OPENMP,
                                       EW_KERNEL_DEFAULT},
        &m[0]));
    OK(ew_cartesian_multipole_create(
        &(ew_multipole_kernel_options){EW_ABI_VERSION,
                                       sizeof(ew_multipole_kernel_options),
                                       .8,
                                       1,
                                       2,
                                       EW_FLOAT64,
                                       EW_OPENMP,
                                       EW_KERNEL_DEFAULT},
        &m[1]));
    OK(ew_cartesian_multipole_create(
        &(ew_multipole_kernel_options){EW_ABI_VERSION,
                                       sizeof(ew_multipole_kernel_options),
                                       .8,
                                       1,
                                       1,
                                       EW_FLOAT64,
                                       EW_OPENMP,
                                       EW_KERNEL_STRAIN},
        &m[2]));
    const ew_plan_options options = {
        EW_ABI_VERSION, EW_FLOAT64, method, 2., 2.5, {24, 24, 24}, 6, 1};
    OK(ew_plan_create(&CELL, &options, q, 5, e->executor, &e->charge_plan));
    OK(ew_plan_create(&CELL, &options, m, 3, e->executor, &e->dipole_plan));
    /* Plans retain their own kernel references. */
    for (size_t i = 0; i < 5; ++i) ew_kernel_destroy(q[i]);
    for (size_t i = 0; i < 3; ++i) ew_kernel_destroy(m[i]);
    OK(ew_workspace_create(e->charge_plan, e->executor, &e->charge_workspace));
    OK(ew_workspace_create(e->dipole_plan, e->executor, &e->dipole_workspace));
    const double zero[3] = {0};
    OK(ew_multipole_context_create(EW_FLOAT64, zero, volume(&CELL), INFINITY, &e->charge_context));
    OK(ew_multipole_context_create(EW_FLOAT64, zero, volume(&CELL), INFINITY, &e->dipole_context));
    e->charge_outputs[0] = (ew_output){view(e->potential, 1), NULL};
    e->charge_outputs[1] = (ew_output){view(e->charge_field, 2), e->charge_context};
    e->charge_outputs[2] = (ew_output){view(e->charge_gradient, 3), e->charge_context};
    e->charge_outputs[3] = (ew_output){view(e->potential_strain, 3), NULL};
    e->charge_outputs[4] = (ew_output){view(e->charge_strain, 4), e->charge_context};
    e->dipole_outputs[0] = (ew_output){view(e->dipole_field, 2), e->dipole_context};
    e->dipole_outputs[1] = (ew_output){view(e->dipole_gradient, 3), e->dipole_context};
    e->dipole_outputs[2] = (ew_output){view(e->dipole_strain, 4), e->dipole_context};
}
static void update_cell(Evaluation* e, const ew_cell* cell)
{
    OK(ew_plan_update_cell(e->charge_plan, cell, e->executor));
    OK(ew_plan_update_cell(e->dipole_plan, cell, e->executor));
    ew_workspace_destroy(e->charge_workspace);
    ew_workspace_destroy(e->dipole_workspace);
    OK(ew_workspace_create(e->charge_plan, e->executor, &e->charge_workspace));
    OK(ew_workspace_create(e->dipole_plan, e->executor, &e->dipole_workspace));
    e->cell = *cell;
}
static Observables evaluate(Evaluation* e, const double positions[2][3], const double dipoles[2][3])
{
    double mq[3] = {0}, mm[3] = {0};
    for (size_t i = 0; i < 2; ++i)
        for (size_t a = 0; a < 3; ++a)
        {
            mq[a] += CHARGES[i] * positions[i][a];
            mm[a] += dipoles[i][a];
        }
    OK(ew_multipole_context_update(e->charge_context, mq, volume(&e->cell), e->permittivity));
    OK(ew_multipole_context_update(e->dipole_context, mm, volume(&e->cell), e->permittivity));
    const ew_tensor_view   p = view(positions, 2), q = view(CHARGES, 1), m = view(dipoles, 2);
    const ew_neighbor_view neighbors = {
        EW_ALL_PAIRS, 2, NULL, 0, NULL, 0, NULL, 0, NULL, 0, EW_FLOAT64, EW_HOST_MEMORY, -1};
    OK(ew_evaluate(e->charge_plan,
                   EW_COMPLETE,
                   &p,
                   &q,
                   e->charge_outputs,
                   5,
                   &neighbors,
                   e->charge_workspace,
                   e->executor,
                   EW_OVERWRITE));
    OK(ew_evaluate(e->dipole_plan,
                   EW_COMPLETE,
                   &p,
                   &m,
                   e->dipole_outputs,
                   3,
                   &neighbors,
                   e->dipole_workspace,
                   e->executor,
                   EW_OVERWRITE));
    OK(ew_executor_synchronize(e->executor));
    /* E = -grad(phi), including its spatial and strain derivatives. */
    for (size_t i = 0; i < 2; ++i)
        for (size_t a = 0; a < 3; ++a)
        {
            e->charge_field[i][a] *= -1;
            e->dipole_field[i][a] *= -1;
            for (size_t b = 0; b < 3; ++b)
            {
                e->charge_gradient[i][a][b] *= -1;
                e->dipole_gradient[i][a][b] *= -1;
                for (size_t c = 0; c < 3; ++c)
                {
                    e->charge_strain[i][a][b][c] *= -1;
                    e->dipole_strain[i][a][b][c] *= -1;
                }
            }
        }
    Observables result = {0};
    for (size_t i = 0; i < 2; ++i)
    {
        result.energy[0] += .5 * CHARGES[i] * e->potential[i];
        double field[3];
        for (size_t a = 0; a < 3; ++a)
        {
            field[a] = e->charge_field[i][a] + e->dipole_field[i][a];
            result.energy[1] -= dipoles[i][a] * e->charge_field[i][a];
            result.energy[2] -= .5 * dipoles[i][a] * e->dipole_field[i][a];
            result.source_gradient[i][a] = -field[a];
            result.force[i][a]           = CHARGES[i] * field[a];
            for (size_t c = 0; c < 3; ++c)
                result.force[i][a] +=
                    dipoles[i][c] * (e->charge_gradient[i][c][a] + e->dipole_gradient[i][c][a]);
            for (size_t b = 0; b < 3; ++b)
            {
                result.virial[0][a][b] -= .5 * CHARGES[i] * e->potential_strain[i][a][b];
                for (size_t c = 0; c < 3; ++c)
                {
                    result.virial[1][a][b] += dipoles[i][c] * e->charge_strain[i][c][a][b];
                    result.virial[2][a][b] += .5 * dipoles[i][c] * e->dipole_strain[i][c][a][b];
                }
            }
        }
        for (size_t a = 0; a < 3; ++a)
        {
            size_t b = (a + 1) % 3, c = (a + 2) % 3;
            result.torque[i][a] = dipoles[i][b] * field[c] - dipoles[i][c] * field[b];
        }
    }
    /* The scalar potential fixes k=0 to zero. Add its charge surface energy
     * explicitly. Vector kernels already include their boundary fields.
     * At fixed fractional positions d Mq_c / d epsilon_ab = delta_ca Mq_b. */
    const double gamma   = 2 * acos(-1.) / ((2 * e->permittivity + 1) * volume(&e->cell));
    double       squared = 0;
    for (size_t a = 0; a < 3; ++a) squared += mq[a] * mq[a];
    result.energy[0] += gamma * squared;
    for (size_t a = 0; a < 3; ++a)
        for (size_t b = 0; b < 3; ++b)
            result.virial[0][a][b] += gamma * ((a == b ? squared : 0) - 2 * mq[a] * mq[b]);
    return result;
}
static double energy(Observables values)
{
    return values.energy[0] + values.energy[1] + values.energy[2];
}
static void destroy(Evaluation* e)
{
    ew_workspace_destroy(e->charge_workspace);
    ew_workspace_destroy(e->dipole_workspace);
    ew_plan_destroy(e->charge_plan);
    ew_plan_destroy(e->dipole_plan);
    ew_context_destroy(e->charge_context);
    ew_context_destroy(e->dipole_context);
    ew_executor_destroy(e->executor);
}

int main(void)
{
    Observables reference[2];
#ifdef LIBEWALD_HAS_FFTW
    const int methods = 2;
#else
    const int methods = 1;
#endif
    const double h = 1.e-5;
    for (int method = 0; method < methods; ++method)
    {
        Evaluation e;
        prepare(&e, method == 0 ? EW_DIRECT : EW_PME);
        const Observables values = evaluate(&e, POSITIONS, DIPOLES);
        for (size_t i = 0; i < 2; ++i)
            printf(
                "%s, particle %zu:\n  force = [% .12e, % .12e, % .12e]\n"
                "  torque = [% .12e, % .12e, % .12e]\n"
                "  dipole source gradient = [% .12e, % .12e, % .12e]\n",
                method == 0 ? "direct" : "PME",
                i,
                values.force[i][0],
                values.force[i][1],
                values.force[i][2],
                values.torque[i][0],
                values.torque[i][1],
                values.torque[i][2],
                values.source_gradient[i][0],
                values.source_gradient[i][1],
                values.source_gradient[i][2]);
        double plus[2][3], minus[2][3];
        memcpy(plus, POSITIONS, sizeof(plus));
        memcpy(minus, POSITIONS, sizeof(minus));
        plus[0][0] += h;
        minus[0][0] -= h;
        double force_fd =
            -(energy(evaluate(&e, plus, DIPOLES)) - energy(evaluate(&e, minus, DIPOLES))) / (2 * h);
        memcpy(plus, DIPOLES, sizeof(plus));
        memcpy(minus, DIPOLES, sizeof(minus));
        plus[0][0]  = cos(h) * DIPOLES[0][0] - sin(h) * DIPOLES[0][1];
        plus[0][1]  = sin(h) * DIPOLES[0][0] + cos(h) * DIPOLES[0][1];
        minus[0][0] = cos(h) * DIPOLES[0][0] + sin(h) * DIPOLES[0][1];
        minus[0][1] = -sin(h) * DIPOLES[0][0] + cos(h) * DIPOLES[0][1];
        double torque_fd =
            -(energy(evaluate(&e, POSITIONS, plus)) - energy(evaluate(&e, POSITIONS, minus))) /
            (2 * h);
        memcpy(plus, DIPOLES, sizeof(plus));
        memcpy(minus, DIPOLES, sizeof(minus));
        plus[0][0] += h;
        minus[0][0] -= h;
        double source_fd =
            (energy(evaluate(&e, POSITIONS, plus)) - energy(evaluate(&e, POSITIONS, minus))) /
            (2 * h);
        const double tolerance = method == 0 ? 1.e-8 : 2.e-6;
        close_enough(values.force[0][0], force_fd, tolerance, "force");
        close_enough(values.torque[0][2], torque_fd, tolerance, "torque");
        close_enough(values.source_gradient[0][0], source_fd, tolerance, "source gradient");
        printf("  total energy = %.12e\n  FD errors (force, torque, source) = %.3e, %.3e, %.3e\n",
               energy(values),
               fabs(values.force[0][0] - force_fd),
               fabs(values.torque[0][2] - torque_fd),
               fabs(values.source_gradient[0][0] - source_fd));
        for (size_t boundary = 0; boundary < 2; ++boundary)
        {
            e.permittivity         = boundary == 0 ? INFINITY : 1.;
            Observables analytical = evaluate(&e, POSITIONS, DIPOLES);
            double      error      = 0;
            for (size_t a = 0; a < 3; ++a)
                for (size_t b = 0; b < 3; ++b)
                {
                    Observables shifted[2];
                    for (size_t side = 0; side < 2; ++side)
                    {
                        double  step = side == 0 ? h : -h;
                        ew_cell cell = CELL;
                        memcpy(plus, POSITIONS, sizeof(plus));
                        /* Fixed fractional positions and Cartesian dipoles. */
                        for (size_t c = 0; c < 3; ++c)
                            cell.lattice[3 * a + c] += step * CELL.lattice[3 * b + c];
                        for (size_t i = 0; i < 2; ++i) plus[i][a] += step * POSITIONS[i][b];
                        update_cell(&e, &cell);
                        shifted[side] = evaluate(&e, plus, DIPOLES);
                    }
                    for (size_t sector = 0; sector < 3; ++sector)
                    {
                        double fd =
                            -(shifted[0].energy[sector] - shifted[1].energy[sector]) / (2 * h);
                        close_enough(analytical.virial[sector][a][b], fd, 1.e-8, "virial");
                        error = fmax(error, fabs(analytical.virial[sector][a][b] - fd));
                        if (method)
                            close_enough(analytical.virial[sector][a][b],
                                         reference[boundary].virial[sector][a][b],
                                         2.e-6,
                                         "PME/direct virial");
                    }
                }
            update_cell(&e, &CELL);
            printf(
                "%s, %s: energy [qq, q-mu, mu-mu] = [%.12e, %.12e, %.12e]\n  max virial FD error = "
                "%.3e\n",
                method == 0 ? "direct" : "PME",
                boundary == 0 ? "conducting" : "vacuum",
                analytical.energy[0],
                analytical.energy[1],
                analytical.energy[2],
                error);
            if (boundary == 1)
            {
                /* Independent surface-term check, including the q-mu cross term. */
                double mq[3] = {0}, total[3] = {0}, squared = 0;
                for (size_t a = 0; a < 3; ++a)
                {
                    for (size_t i = 0; i < 2; ++i)
                    {
                        mq[a] += CHARGES[i] * POSITIONS[i][a];
                        total[a] += DIPOLES[i][a];
                    }
                    total[a] += mq[a];
                    squared += total[a] * total[a];
                }
                const double gamma = 2 * acos(-1.) / (3 * volume(&CELL));
                close_enough(
                    energy(analytical) - energy(values), gamma * squared, 1.e-12, "surface energy");
                for (size_t a = 0; a < 3; ++a)
                    for (size_t b = 0; b < 3; ++b)
                    {
                        double difference = 0;
                        for (size_t k = 0; k < 3; ++k)
                            difference += analytical.virial[k][a][b] - values.virial[k][a][b];
                        close_enough(difference,
                                     gamma * ((a == b ? squared : 0) - 2 * total[a] * mq[b]),
                                     1.e-12,
                                     "surface virial");
                    }
            }
            if (method)
                for (size_t sector = 0; sector < 3; ++sector)
                    close_enough(analytical.energy[sector],
                                 reference[boundary].energy[sector],
                                 2.e-6,
                                 "PME/direct energy");
            else
                reference[boundary] = analytical;
        }
        destroy(&e);
    }
    return 0;
}
