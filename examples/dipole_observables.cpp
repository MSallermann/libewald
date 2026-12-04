#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <libewald/ewald.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/multipole.hpp>
#include <libewald/kernels/multipole_observables.hpp>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace
{
libewald::PeriodicCell<> example_cell()
{
    libewald::PeriodicCell<>::matrix_type lattice;
    lattice(0, 0) = 6.1;
    lattice(1, 1) = 6.4;
    lattice(2, 2) = 6.7;
    lattice(0, 1) = 0.4;
    lattice(1, 2) = 0.3;
    return libewald::PeriodicCell<>(lattice);
}

libewald::MultipoleZeroModeContext<> dipole_zero_mode_context(
    const libewald::PeriodicCell<>&         cell,
    const libewald::TensorField<double, 3>& dipoles,
    double external_permittivity = std::numeric_limits<double>::infinity())
{
    libewald::MultipoleZeroModeContext<> context;
    context.volume                = cell.volume();
    context.external_permittivity = external_permittivity;
    for (std::size_t particle = 0; particle < dipoles.size(); ++particle)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            context.total_dipole(axis) += dipoles(particle, axis);
        }
    }
    return context;
}

libewald::MultipoleZeroModeContext<> charge_field_zero_mode_context(
    const libewald::PeriodicCell<>&         cell,
    const libewald::TensorField<double, 3>& positions,
    const libewald::TensorField<double>&    charges,
    double external_permittivity = std::numeric_limits<double>::infinity())
{
    libewald::MultipoleZeroModeContext<> context;
    context.volume                = cell.volume();
    context.external_permittivity = external_permittivity;
    for (std::size_t particle = 0; particle < charges.size(); ++particle)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            context.total_dipole(axis) += charges(particle) * positions(particle, axis);
        }
    }
    return context;
}

void rotate_dipole_about_z(libewald::TensorField<double, 3>& dipoles,
                           std::size_t                       particle,
                           double                            angle)
{
    const double cosine  = std::cos(angle);
    const double sine    = std::sin(angle);
    const double x       = dipoles(particle, 0);
    const double y       = dipoles(particle, 1);
    dipoles(particle, 0) = cosine * x - sine * y;
    dipoles(particle, 1) = sine * x + cosine * y;
}

void print_vector(const char* label, const libewald::Tensor<double, 3>& value)
{
    std::cout << "  " << label << " = [" << value(0) << ", " << value(1) << ", " << value(2)
              << "]\n";
}

template <libewald::detail::TensorArgument Left, libewald::detail::TensorArgument Right>
libewald::Tensor<double, 3> cross_product(const Left& left, const Right& right)
{
    libewald::Tensor<double, 3> result;
    result(0) = left(1) * right(2) - left(2) * right(1);
    result(1) = left(2) * right(0) - left(0) * right(2);
    result(2) = left(0) * right(1) - left(1) * right(0);
    return result;
}

/** @brief Fields and their nine cell responses, owned by this example's caller. */
struct MixedFields
{
    libewald::TensorField<double>          potential;
    libewald::TensorField<double, 3>       charge_field, dipole_field;
    libewald::TensorField<double, 3, 3>    potential_strain;
    libewald::TensorField<double, 3, 3, 3> charge_strain, dipole_strain;

    explicit MixedFields(std::size_t n)
        : potential(n),
          charge_field(n),
          dipole_field(n),
          potential_strain(n),
          charge_strain(n),
          dipole_strain(n)
    {
    }
};

/** @brief Application energy and virial, with sectors ordered qq, q-mu, mu-mu. */
struct MixedObservables
{
    std::array<double, 3>                         energy{};
    std::array<libewald::Tensor<double, 3, 3>, 3> virial{};
};

/** @brief Apply W_ab = -dU/d epsilon_ab to the mixed energy coupling. */
MixedObservables contract_fields(const MixedFields&                          fields,
                                 const libewald::TensorField<double>&        charges,
                                 const libewald::TensorField<double, 3>&     dipoles,
                                 const libewald::MultipoleZeroModeContext<>& charge_context)
{
    MixedObservables result;
    for (std::size_t i = 0; i < charges.size(); ++i)
    {
        result.energy[0] += 0.5 * charges(i) * fields.potential(i);
        for (std::size_t c = 0; c < 3; ++c)
        {
            // Cross pairs count once; same-source interactions count twice.
            result.energy[1] -= dipoles(i, c) * fields.charge_field(i, c);
            result.energy[2] -= 0.5 * dipoles(i, c) * fields.dipole_field(i, c);
        }
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b)
            {
                result.virial[0](a, b) -= 0.5 * charges(i) * fields.potential_strain(i, a, b);
                for (std::size_t c = 0; c < 3; ++c)
                {
                    result.virial[1](a, b) += dipoles(i, c) * fields.charge_strain(i, c, a, b);
                    result.virial[2](a, b) +=
                        0.5 * dipoles(i, c) * fields.dipole_strain(i, c, a, b);
                }
            }
    }

    // CoulombPotentialKernel omits the charge surface potential. Add its energy
    // and derivative here. The vector kernels already supply their boundary terms.
    const auto&  moment = charge_context.total_dipole;
    const double gamma =
        2.0 * std::numbers::pi /
        ((2.0 * charge_context.external_permittivity + 1.0) * charge_context.volume);
    double moment_squared = 0.0;
    for (std::size_t a = 0; a < 3; ++a) moment_squared += moment(a) * moment(a);
    result.energy[0] += gamma * moment_squared;
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = 0; b < 3; ++b)
            // At fixed fractional positions dM^q_c/d epsilon_ab = delta_ca M^q_b.
            result.virial[0](a, b) +=
                gamma * ((a == b ? moment_squared : 0.0) - 2.0 * moment(a) * moment(b));
    return result;
}

void require_close(double actual, double expected, double tolerance, const char* check)
{
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > tolerance)
        throw std::runtime_error(std::string(check) + " failed");
}

/** @brief Check every sector and all nine components at two boundary conditions. */
template <class Evaluate>
std::array<MixedObservables, 2> validate_virials(const char*                             method,
                                                 const libewald::PeriodicCell<>&         cell,
                                                 const libewald::TensorField<double, 3>& positions,
                                                 const libewald::TensorField<double>&    charges,
                                                 const libewald::TensorField<double, 3>& dipoles,
                                                 Evaluate&&                              evaluate)
{
    constexpr double                step = 1.e-5;
    const std::array                permittivities{std::numeric_limits<double>::infinity(), 1.0};
    std::array<MixedObservables, 2> results;
    for (std::size_t boundary = 0; boundary < permittivities.size(); ++boundary)
    {
        const double permittivity = permittivities[boundary];
        auto&        analytical   = results[boundary];
        analytical                = evaluate(cell, positions, permittivity);
        std::array<double, 3> errors{};
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b)
            {
                std::array<MixedObservables, 2> shifted;
                for (std::size_t side = 0; side < 2; ++side)
                {
                    const double h       = side == 0 ? step : -step;
                    auto         lattice = cell.lattice();
                    auto         points  = positions;
                    // A'=(I+epsilon)A and r'=(I+epsilon)r, with dipoles fixed.
                    for (std::size_t c = 0; c < 3; ++c) lattice(a, c) += h * cell.lattice()(b, c);
                    for (std::size_t i = 0; i < positions.size(); ++i)
                        points(i, a) += h * positions(i, b);
                    shifted[side] =
                        evaluate(libewald::PeriodicCell<>(lattice), points, permittivity);
                }
                for (std::size_t sector = 0; sector < 3; ++sector)
                {
                    const double reference =
                        -(shifted[0].energy[sector] - shifted[1].energy[sector]) / (2.0 * step);
                    require_close(analytical.virial[sector](a, b),
                                  reference,
                                  1.e-8,
                                  "Finite-difference virial");
                    errors[sector] = std::max(
                        errors[sector], std::abs(analytical.virial[sector](a, b) - reference));
                }
            }
        // Restore the prepared plans after the cell perturbations.
        evaluate(cell, positions, permittivity);
        std::cout << method << ", " << (boundary == 0 ? "conducting" : "vacuum")
                  << ": energy [qq, q-mu, mu-mu] = [" << analytical.energy[0] << ", "
                  << analytical.energy[1] << ", " << analytical.energy[2] << "]\n"
                  << "  virial (all nine components):\n";
        for (std::size_t a = 0; a < 3; ++a)
        {
            std::cout << "  [";
            for (std::size_t b = 0; b < 3; ++b)
                std::cout << (b == 0 ? "" : ", ")
                          << analytical.virial[0](a, b) + analytical.virial[1](a, b) +
                                 analytical.virial[2](a, b);
            std::cout << "]\n";
        }
        std::cout << "  maximum FD errors [qq, q-mu, mu-mu] = [" << errors[0] << ", " << errors[1]
                  << ", " << errors[2] << "]\n";
    }

    // Independently check the full surface term gamma |M^q+M^mu|^2, including
    // the cross contribution. It is already present in the energies above.
    const auto   charge_context = charge_field_zero_mode_context(cell, positions, charges, 1.0);
    const auto   dipole_context = dipole_zero_mode_context(cell, dipoles, 1.0);
    const double gamma          = 2.0 * std::numbers::pi / (3.0 * cell.volume());
    libewald::Tensor<double, 3> total_moment;
    double                      moment_squared = 0.0, energy_difference = 0.0;
    for (std::size_t c = 0; c < 3; ++c)
    {
        total_moment(c) = charge_context.total_dipole(c) + dipole_context.total_dipole(c);
        moment_squared += total_moment(c) * total_moment(c);
        energy_difference += results[1].energy[c] - results[0].energy[c];
    }
    require_close(energy_difference, gamma * moment_squared, 1.e-12, "Surface energy");
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = 0; b < 3; ++b)
        {
            double difference = 0.0;
            for (std::size_t sector = 0; sector < 3; ++sector)
                difference += results[1].virial[sector](a, b) - results[0].virial[sector](a, b);
            const double expected =
                gamma * ((a == b ? moment_squared : 0.0) -
                         2.0 * total_moment(a) * charge_context.total_dipole(b));
            require_close(difference, expected, 1.e-12, "Surface virial");
        }
    return results;
}

}  // namespace

int main()
{
    const auto                         cell = example_cell();
    constexpr libewald::EwaldCutoffs<> cutoffs{
        .real_space       = 2.0,
        .reciprocal_space = 2.5,
    };

    libewald::TensorField<double, 3> positions(2);
    positions(0, 0) = 0.25;
    positions(0, 1) = 0.10;
    positions(0, 2) = 0.15;
    positions(1, 0) = 1.35;
    positions(1, 1) = 1.20;
    positions(1, 2) = 0.6;

    libewald::TensorField<double, 3> dipoles(2);
    dipoles(0, 0) = 1.0;
    dipoles(0, 1) = 0.2;
    dipoles(0, 2) = -0.4;
    dipoles(1, 0) = -0.3;
    dipoles(1, 1) = 0.8;
    dipoles(1, 2) = 0.5;

    libewald::TensorField<double> charges(2);
    charges(0) = 1.0;
    charges(1) = -1.0;  // Neutral cell; no background convention is needed.

    // Prepare plans, scratch storage, and outputs once, before the evaluation loop.
    const libewald::OpenMPExecutor       executor(2);
    const libewald::AllPairsNeighborList neighbors(positions.size());
    libewald::EwaldPlan                  potential_plan(
        cell, libewald::CoulombPotentialKernel<>(0.8), cutoffs, executor);
    libewald::EwaldWorkspace<libewald::CoulombPotentialKernel<>> potential_workspace(
        potential_plan.reciprocal_vectors().size(), executor);
    MixedFields fields(positions.size());

    libewald::EwaldPlan charge_field_plan(
        cell, libewald::MultipoleKernel<0, 0>(0.8), cutoffs, executor);
    libewald::EwaldWorkspace<libewald::MultipoleKernel<0, 0>> charge_field_workspace(
        charge_field_plan.reciprocal_vectors().size(), executor);

    const libewald::EwaldPlan charge_gradient_plan(
        cell, libewald::MultipoleKernel<0, 1>(0.8), cutoffs, executor);
    libewald::EwaldWorkspace<libewald::MultipoleKernel<0, 1>> charge_gradient_workspace(
        charge_gradient_plan.reciprocal_vectors().size(), executor);
    libewald::TensorField<double, 3, 3> charge_field_gradients(positions.size());

    libewald::EwaldPlan dipole_field_plan(
        cell, libewald::MultipoleKernel<1, 0>(0.8), cutoffs, executor);
    libewald::EwaldWorkspace<libewald::MultipoleKernel<1, 0>> dipole_field_workspace(
        dipole_field_plan.reciprocal_vectors().size(), executor);

    const libewald::EwaldPlan dipole_gradient_plan(
        cell, libewald::MultipoleKernel<1, 1>(0.8), cutoffs, executor);
    libewald::EwaldWorkspace<libewald::MultipoleKernel<1, 1>> dipole_gradient_workspace(
        dipole_gradient_plan.reciprocal_vectors().size(), executor);
    libewald::TensorField<double, 3, 3> dipole_field_gradients(positions.size());

    const auto charge_context = charge_field_zero_mode_context(cell, positions, charges);
    const auto dipole_context = dipole_zero_mode_context(cell, dipoles);
    libewald::evaluate_into(potential_plan,
                            positions,
                            charges,
                            fields.potential.view(),
                            {},
                            potential_workspace,
                            neighbors,
                            executor);
    libewald::evaluate_into(charge_field_plan,
                            positions,
                            charges,
                            fields.charge_field.view(),
                            charge_context,
                            charge_field_workspace,
                            neighbors,
                            executor);
    libewald::evaluate_into(charge_gradient_plan,
                            positions,
                            charges,
                            charge_field_gradients.view(),
                            charge_context,
                            charge_gradient_workspace,
                            neighbors,
                            executor);
    libewald::evaluate_into(dipole_field_plan,
                            positions,
                            dipoles,
                            fields.dipole_field.view(),
                            dipole_context,
                            dipole_field_workspace,
                            neighbors,
                            executor);
    libewald::evaluate_into(dipole_gradient_plan,
                            positions,
                            dipoles,
                            dipole_field_gradients.view(),
                            dipole_context,
                            dipole_gradient_workspace,
                            neighbors,
                            executor);

    // Reuse the same plans and output arrays for finite-difference energies.
    const auto total_mixed_energy = [&](const auto& points, const auto& moments)
    {
        libewald::evaluate_into(potential_plan,
                                points,
                                charges,
                                fields.potential.view(),
                                {},
                                potential_workspace,
                                neighbors,
                                executor);
        libewald::evaluate_into(charge_field_plan,
                                points,
                                charges,
                                fields.charge_field.view(),
                                charge_field_zero_mode_context(cell, points, charges),
                                charge_field_workspace,
                                neighbors,
                                executor);
        libewald::evaluate_into(dipole_field_plan,
                                points,
                                moments,
                                fields.dipole_field.view(),
                                dipole_zero_mode_context(cell, moments),
                                dipole_field_workspace,
                                neighbors,
                                executor);
        double energy = 0.0;
        for (std::size_t particle = 0; particle < moments.size(); ++particle)
        {
            energy += 0.5 * libewald::charge_energy(charges(particle), fields.potential(particle));
            // Count charge-dipole pairs once, and identical-source pairs with 1/2.
            energy += libewald::multipole_energy(moments[particle], fields.charge_field[particle]);
            energy +=
                0.5 * libewald::multipole_energy(moments[particle], fields.dipole_field[particle]);
        }
        return energy;
    };
    double                      analytic_force = 0.0;
    libewald::Tensor<double, 3> analytic_torque;

    std::cout << std::setprecision(12) << std::scientific;
    std::cout << "Mixed charge-dipole Ewald observables\n";
    for (std::size_t particle = 0; particle < dipoles.size(); ++particle)
    {
        libewald::Tensor<double, 3>    electric_field;
        libewald::Tensor<double, 3, 3> field_gradient;
        for (std::size_t component = 0; component < 3; ++component)
        {
            electric_field(component) =
                fields.charge_field(particle, component) + fields.dipole_field(particle, component);
            for (std::size_t derivative = 0; derivative < 3; ++derivative)
            {
                field_gradient(component, derivative) =
                    charge_field_gradients(particle, component, derivative) +
                    dipole_field_gradients(particle, component, derivative);
            }
        }

        const double charge_energy =
            libewald::charge_energy(charges(particle), fields.potential(particle));
        const double dipole_energy = libewald::multipole_energy(dipoles[particle], electric_field);
        const auto   charge_force_value = libewald::charge_force(charges(particle), electric_field);
        const auto   dipole_force_value =
            libewald::multipole_force(dipoles[particle], field_gradient);
        libewald::Tensor<double, 3> total_force;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            total_force(axis) = charge_force_value(axis) + dipole_force_value(axis);
        }
        const auto torque = cross_product(dipoles[particle], electric_field);
        const auto source_gradient =
            libewald::multipole_source_gradient(dipoles[particle], electric_field);
        if (particle == 0)
        {
            analytic_force  = total_force(0);
            analytic_torque = torque;
        }

        std::cout << "particle " << particle << ":\n";
        std::cout << "  charge energy = " << charge_energy << "\n";
        std::cout << "  local dipole energy = " << dipole_energy << "\n";
        print_vector("force", total_force);
        print_vector("torque", torque);
        print_vector("dipole source gradient", source_gradient);
    }

    const double     total_energy           = total_mixed_energy(positions, dipoles);
    constexpr double finite_difference_step = 1.0e-5;
    auto             displaced_plus         = positions;
    auto             displaced_minus        = positions;
    displaced_plus(0, 0) += finite_difference_step;
    displaced_minus(0, 0) -= finite_difference_step;
    const double finite_difference_force = -(total_mixed_energy(displaced_plus, dipoles) -
                                             total_mixed_energy(displaced_minus, dipoles)) /
                                           (2.0 * finite_difference_step);

    auto rotated_plus  = dipoles;
    auto rotated_minus = dipoles;
    rotate_dipole_about_z(rotated_plus, 0, finite_difference_step);
    rotate_dipole_about_z(rotated_minus, 0, -finite_difference_step);
    const double finite_difference_torque = -(total_mixed_energy(positions, rotated_plus) -
                                              total_mixed_energy(positions, rotated_minus)) /
                                            (2.0 * finite_difference_step);

    std::cout << "total energy = " << total_energy << "\n";
    std::cout << "particle 0 x force: analytic = " << analytic_force
              << ", finite difference = " << finite_difference_force << "\n";
    std::cout << "particle 0 z torque: analytic = " << analytic_torque(2)
              << ", finite difference = " << finite_difference_torque << "\n";
    require_close(analytic_force, finite_difference_force, 1.e-8, "Force");
    require_close(analytic_torque(2), finite_difference_torque, 1.e-8, "Torque");

    // Strain responses use the ordinary prepared-plan interface. Reuse the
    // three field plans above, plus these three derivative plans and workspaces.
    const auto potential_strain = libewald::StrainDerivativeKernel{potential_plan.kernel()};
    const auto charge_strain    = libewald::StrainDerivativeKernel{charge_field_plan.kernel()};
    const auto dipole_strain    = libewald::StrainDerivativeKernel{dipole_field_plan.kernel()};
    libewald::EwaldPlan potential_strain_plan(cell, potential_strain, cutoffs, executor);
    libewald::EwaldPlan charge_strain_plan(cell, charge_strain, cutoffs, executor);
    libewald::EwaldPlan dipole_strain_plan(cell, dipole_strain, cutoffs, executor);
    libewald::EwaldWorkspace<libewald::StrainDerivativeKernel<libewald::CoulombPotentialKernel<>>>
        potential_strain_workspace(potential_strain_plan.reciprocal_vectors().size(), executor);
    libewald::EwaldWorkspace<libewald::StrainDerivativeKernel<libewald::MultipoleKernel<0, 0>>>
        charge_strain_workspace(charge_strain_plan.reciprocal_vectors().size(), executor);
    libewald::EwaldWorkspace<libewald::StrainDerivativeKernel<libewald::MultipoleKernel<1, 0>>>
               dipole_strain_workspace(dipole_strain_plan.reciprocal_vectors().size(), executor);
    const auto direct_evaluate =
        [&](const auto& current_cell, const auto& points, double permittivity)
    {
        potential_plan.update_cell(current_cell, executor);
        potential_workspace.prepare(potential_plan.reciprocal_vectors().size(), executor);
        charge_field_plan.update_cell(current_cell, executor);
        charge_field_workspace.prepare(charge_field_plan.reciprocal_vectors().size(), executor);
        dipole_field_plan.update_cell(current_cell, executor);
        dipole_field_workspace.prepare(dipole_field_plan.reciprocal_vectors().size(), executor);
        potential_strain_plan.update_cell(current_cell, executor);
        potential_strain_workspace.prepare(potential_strain_plan.reciprocal_vectors().size(),
                                           executor);
        charge_strain_plan.update_cell(current_cell, executor);
        charge_strain_workspace.prepare(charge_strain_plan.reciprocal_vectors().size(), executor);
        dipole_strain_plan.update_cell(current_cell, executor);
        dipole_strain_workspace.prepare(dipole_strain_plan.reciprocal_vectors().size(), executor);
        const auto qc = charge_field_zero_mode_context(current_cell, points, charges, permittivity);
        const auto mc = dipole_zero_mode_context(current_cell, dipoles, permittivity);
        libewald::evaluate_into(potential_plan,
                                points,
                                charges,
                                fields.potential.view(),
                                {},
                                potential_workspace,
                                neighbors,
                                executor);
        libewald::evaluate_into(charge_field_plan,
                                points,
                                charges,
                                fields.charge_field.view(),
                                qc,
                                charge_field_workspace,
                                neighbors,
                                executor);
        libewald::evaluate_into(dipole_field_plan,
                                points,
                                dipoles,
                                fields.dipole_field.view(),
                                mc,
                                dipole_field_workspace,
                                neighbors,
                                executor);
        libewald::evaluate_into(potential_strain_plan,
                                points,
                                charges,
                                fields.potential_strain.view(),
                                {},
                                potential_strain_workspace,
                                neighbors,
                                executor);
        libewald::evaluate_into(charge_strain_plan,
                                points,
                                charges,
                                fields.charge_strain.view(),
                                qc,
                                charge_strain_workspace,
                                neighbors,
                                executor);
        libewald::evaluate_into(dipole_strain_plan,
                                points,
                                dipoles,
                                fields.dipole_strain.view(),
                                mc,
                                dipole_strain_workspace,
                                neighbors,
                                executor);
        return contract_fields(fields, charges, dipoles, qc);
    };
    [[maybe_unused]] const auto direct =
        validate_virials("direct", cell, positions, charges, dipoles, direct_evaluate);

#ifdef LIBEWALD_HAS_FFTW
    // One source FFT for charges and one for dipoles. Each inverse FFT batches
    // the fields with all nine responses. Sources of different ranks use separate plans.
    const libewald::ParticleMeshParameters<> mesh_parameters{
        {24, 24, 24}, cutoffs.reciprocal_space, cutoffs.real_space};
    libewald::ParticleMeshFieldPlan      charge_mesh_plan(cell,
                                                          mesh_parameters,
                                                          libewald::FftwBackend<>(1),
                                                          libewald::BSplineMeshInterpolation<6>{},
                                                          executor,
                                                          potential_plan.kernel(),
                                                          charge_field_plan.kernel(),
                                                          potential_strain,
                                                          charge_strain);
    libewald::ParticleMeshFieldPlan      dipole_mesh_plan(cell,
                                                          mesh_parameters,
                                                          libewald::FftwBackend<>(1),
                                                          libewald::BSplineMeshInterpolation<6>{},
                                                          executor,
                                                          dipole_field_plan.kernel(),
                                                          dipole_strain);
    libewald::ParticleMeshFieldWorkspace charge_mesh_workspace(charge_mesh_plan, executor);
    libewald::ParticleMeshFieldWorkspace dipole_mesh_workspace(dipole_mesh_plan, executor);
    const auto                           mesh_evaluate =
        [&](const auto& current_cell, const auto& points, double permittivity)
    {
        charge_mesh_plan.update_cell(current_cell, executor);
        dipole_mesh_plan.update_cell(current_cell, executor);
        const auto qc = charge_field_zero_mode_context(current_cell, points, charges, permittivity);
        const auto mc = dipole_zero_mode_context(current_cell, dipoles, permittivity);
        const libewald::CoulombPotentialKernel<>::zero_mode_context_type potential_context{};
        libewald::evaluate_into(charge_mesh_plan,
                                points,
                                charges,
                                std::tuple{fields.potential.view(),
                                           fields.charge_field.view(),
                                           fields.potential_strain.view(),
                                           fields.charge_strain.view()},
                                std::tuple{potential_context, qc, potential_context, qc},
                                charge_mesh_workspace,
                                neighbors,
                                executor);
        libewald::evaluate_into(dipole_mesh_plan,
                                points,
                                dipoles,
                                std::tuple{fields.dipole_field.view(), fields.dipole_strain.view()},
                                std::tuple{mc, mc},
                                dipole_mesh_workspace,
                                neighbors,
                                executor);
        return contract_fields(fields, charges, dipoles, qc);
    };
    const auto mesh = validate_virials("PME", cell, positions, charges, dipoles, mesh_evaluate);
    double     energy_error = 0.0, virial_error = 0.0;
    for (std::size_t boundary = 0; boundary < 2; ++boundary)
        for (std::size_t sector = 0; sector < 3; ++sector)
        {
            energy_error =
                std::max(energy_error,
                         std::abs(mesh[boundary].energy[sector] - direct[boundary].energy[sector]));
            for (std::size_t a = 0; a < 3; ++a)
                for (std::size_t b = 0; b < 3; ++b)
                    virial_error = std::max(virial_error,
                                            std::abs(mesh[boundary].virial[sector](a, b) -
                                                     direct[boundary].virial[sector](a, b)));
        }
    require_close(energy_error, 0.0, 2.e-6, "PME/direct energy");
    require_close(virial_error, 0.0, 2.e-6, "PME/direct virial");
    std::cout << "max PME/direct energy difference = " << energy_error << '\n'
              << "max PME/direct virial difference = " << virial_error << '\n';
#endif
}
