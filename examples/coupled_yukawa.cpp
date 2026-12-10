#include <libewald/ewald/evaluation.hpp>
/** @file coupled_yukawa.cpp
 * @brief Custom tensor kernel: fields, spatial/source/cell derivatives, and energy postprocessing.
 */
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <libewald/ewald.hpp>

#include "coupled_yukawa.hpp"

namespace
{
using namespace libewald;
using Kernel = example::CoupledYukawaKernel;

Kernel::zero_mode_context_type context_for(const PeriodicCell<>&         cell,
                                           const TensorField<double, 2>& sources)
{
    Kernel::zero_mode_context_type context;
    context.volume = cell.volume();
    for (std::size_t i = 0; i < sources.size(); ++i)
        for (std::size_t c = 0; c < 2; ++c) context.total_source(c) += sources(i, c);
    return context;
}
}  // namespace

int main()
{
    using namespace libewald;
    PeriodicCell<>::matrix_type lattice;
    lattice(0, 0) = 6.1;
    lattice(1, 1) = 6.4;
    lattice(2, 2) = 6.7;
    lattice(0, 1) = 0.4;
    lattice(1, 2) = 0.3;
    const PeriodicCell<>   cell(lattice);
    TensorField<double, 3> positions(2);
    positions(0, 0) = 0.4;
    positions(0, 1) = 0.7;
    positions(0, 2) = 0.2;
    positions(1, 0) = 1.2;
    positions(1, 1) = 0.1;
    positions(1, 2) = 0.8;
    TensorField<double, 2> sources(2);
    sources(0, 0) = 0.8;
    sources(0, 1) = -0.3;
    sources(1, 0) = -0.4;
    sources(1, 1) = 0.6;

    const Kernel                               kernel(0.7, 0.6);
    const example::CoupledYukawaGradientKernel gradient_kernel(0.7, 0.6);
    const StrainDerivativeKernel               strain_kernel(kernel);
    const EwaldCutoffs<>                       cutoffs{.real_space = 7.2, .reciprocal_space = 2.3};
    const OpenMPExecutor                       executor(2);
    const AllPairsNeighborList                 neighbors(positions.size());
    const auto                                 context = context_for(cell, sources);

    EwaldPlan              field_plan(cell, kernel, cutoffs, executor);
    EwaldPlan              gradient_plan(cell, gradient_kernel, cutoffs, executor);
    EwaldPlan              strain_plan(cell, strain_kernel, cutoffs, executor);
    EwaldWorkspace<Kernel> field_workspace(field_plan.reciprocal_vectors().size(), executor);
    EwaldWorkspace<example::CoupledYukawaGradientKernel> gradient_workspace(
        gradient_plan.reciprocal_vectors().size(), executor);
    EwaldWorkspace<StrainDerivativeKernel<Kernel>> strain_workspace(
        strain_plan.reciprocal_vectors().size(), executor);
    TensorField<double, 2>       field(2), plus(2), minus(2), source_response(2);
    TensorField<double, 2, 3>    gradient(2);
    TensorField<double, 2, 3, 3> strain(2);
    evaluate_into(field_plan,
                  positions,
                  sources,
                  field.view(),
                  context,
                  field_workspace,
                  neighbors,
                  executor);
    evaluate_into(gradient_plan,
                  positions,
                  sources,
                  gradient.view(),
                  context,
                  gradient_workspace,
                  neighbors,
                  executor);
    evaluate_into(strain_plan,
                  positions,
                  sources,
                  strain.view(),
                  context,
                  strain_workspace,
                  neighbors,
                  executor);

    constexpr double h             = 2.e-6;
    double           spatial_error = 0, source_error = 0, strain_error = 0;
    // Check the field at particle zero. Its own periodic-image field is position
    // independent, so moving this particle measures the evaluation-point gradient.
    for (std::size_t a = 0; a < 3; ++a)
    {
        auto shifted = positions;
        shifted(0, a) += h;
        evaluate_into(field_plan,
                      shifted,
                      sources,
                      plus.view(),
                      context,
                      field_workspace,
                      neighbors,
                      executor);
        shifted(0, a) -= 2 * h;
        evaluate_into(field_plan,
                      shifted,
                      sources,
                      minus.view(),
                      context,
                      field_workspace,
                      neighbors,
                      executor);
        for (std::size_t c = 0; c < 2; ++c)
            spatial_error = std::max(
                spatial_error, std::abs(gradient(0, c, a) - (plus(0, c) - minus(0, c)) / (2 * h)));
    }

    // Linearity gives J delta_s = F(delta_s). This basis perturbation selects
    // one column dF(i,c)/ds(1,0); arbitrary perturbations give general JVPs.
    TensorField<double, 2> delta_sources(2);
    delta_sources(1, 0) = 1.0;
    evaluate_into(field_plan,
                  positions,
                  delta_sources,
                  source_response.view(),
                  context_for(cell, delta_sources),
                  field_workspace,
                  neighbors,
                  executor);
    auto perturbed = sources;
    perturbed(1, 0) += h;
    evaluate_into(field_plan,
                  positions,
                  perturbed,
                  plus.view(),
                  context_for(cell, perturbed),
                  field_workspace,
                  neighbors,
                  executor);
    perturbed(1, 0) -= 2 * h;
    evaluate_into(field_plan,
                  positions,
                  perturbed,
                  minus.view(),
                  context_for(cell, perturbed),
                  field_workspace,
                  neighbors,
                  executor);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t c = 0; c < 2; ++c)
            source_error =
                std::max(source_error,
                         std::abs(source_response(i, c) - (plus(i, c) - minus(i, c)) / (2 * h)));

    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = 0; b < 3; ++b)
        {
            for (int sign : {1, -1})
            {
                auto deformed = lattice;
                auto shifted  = positions;
                for (std::size_t c = 0; c < 3; ++c) deformed(a, c) += sign * h * lattice(b, c);
                for (std::size_t i = 0; i < 2; ++i) shifted(i, a) += sign * h * positions(i, b);
                const PeriodicCell<> strained_cell(deformed);
                field_plan.update_cell(strained_cell, executor);
                field_workspace.prepare(field_plan.reciprocal_vectors().size(), executor);
                auto& output = sign > 0 ? plus : minus;
                evaluate_into(field_plan,
                              shifted,
                              sources,
                              output.view(),
                              context_for(strained_cell, sources),
                              field_workspace,
                              neighbors,
                              executor);
            }
            for (std::size_t i = 0; i < 2; ++i)
                for (std::size_t c = 0; c < 2; ++c)
                    strain_error = std::max(
                        strain_error,
                        std::abs(strain(i, c, a, b) - (plus(i, c) - minus(i, c)) / (2 * h)));
        }
    field_plan.update_cell(cell, executor);
    field_workspace.prepare(field_plan.reciprocal_vectors().size(), executor);

    // The energy convention belongs to this application: U = 1/2 sum(s . F).
    // M is symmetric, so dU/ds = F. The virial needs only this local contraction.
    Tensor<double, 3, 3> virial;
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t c = 0; c < 2; ++c)
            for (std::size_t a = 0; a < 3; ++a)
                for (std::size_t b = 0; b < 3; ++b)
                    virial(a, b) -= 0.5 * sources(i, c) * strain(i, c, a, b);

    std::cout << std::scientific << std::setprecision(6) << "Field at particle 0: " << field(0, 0)
              << ", " << field(0, 1) << '\n'
              << "Spatial derivative error: " << spatial_error << '\n'
              << "Source-component derivative error: " << source_error << '\n'
              << "Cell-deformation derivative error: " << strain_error << '\n'
              << "Application virial W_xx: " << virial(0, 0) << '\n';

#ifdef LIBEWALD_HAS_FFTW
    // The same custom kernels work together with one source FFT and a batched inverse.
    std::vector<libewald::FieldKernel<>> mesh_plan_kernels{kernel, gradient_kernel, strain_kernel};
    libewald::PreparedPlan               mesh_plan(cell,
                                                   ParticleMeshParameters<>{{15, 15, 15}, 2.3, 7.2},
                                                   mesh_plan_kernels,
                                                   FftwBackend<>{},
                                                   DynamicBSplineInterpolation<>(4),
                                                   executor);
    auto                                 mesh_workspace = mesh_plan.make_workspace(executor);
    mesh_plan.evaluate_into(positions.view(),
                            sources.view(),
                            std::array{libewald::FieldOutput<double>{field.view(), context},
                                       libewald::FieldOutput<double>{gradient.view(), context},
                                       libewald::FieldOutput<double>{strain.view(), context}},
                            mesh_workspace,
                            neighbors,
                            executor);
    std::cout << "PME field at particle 0: " << field(0, 0) << ", " << field(0, 1) << '\n';
#endif
    return spatial_error < 3.e-7 && source_error < 3.e-7 && strain_error < 3.e-7 ? 0 : 1;
}
