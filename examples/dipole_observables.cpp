#include <cmath>
#include <iomanip>
#include <iostream>
#include <libewald/direct.hpp>
#include <libewald/kernels/coulomb_field.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/dipole_field.hpp>
#include <libewald/kernels/multipole_observables.hpp>
#include <limits>
#include <numbers>

namespace
{
libewald::PeriodicCell cubic_cell(double side_length)
{
    libewald::PeriodicCell::matrix_type lattice;
    lattice(0, 0) = side_length;
    lattice(1, 1) = side_length;
    lattice(2, 2) = side_length;
    return libewald::PeriodicCell(lattice);
}

libewald::MultipoleZeroModeContext dipole_zero_mode_context(
    const libewald::PeriodicCell& cell, const libewald::TensorField<double, 3>& dipoles)
{
    libewald::MultipoleZeroModeContext context;
    context.volume                = cell.volume();
    context.external_permittivity = std::numeric_limits<double>::infinity();
    for (std::size_t particle = 0; particle < dipoles.size(); ++particle)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            context.total_dipole(axis) += dipoles(particle, axis);
        }
    }
    return context;
}

libewald::MultipoleZeroModeContext charge_field_zero_mode_context(
    const libewald::PeriodicCell&           cell,
    const libewald::TensorField<double, 3>& positions,
    const libewald::TensorField<double>&    charges)
{
    libewald::MultipoleZeroModeContext context;
    context.volume                = cell.volume();
    context.external_permittivity = std::numeric_limits<double>::infinity();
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

}  // namespace

int main()
{
    const auto                       cell = cubic_cell(2.0 * std::numbers::pi);
    constexpr libewald::EwaldCutoffs cutoffs{
        .real_space       = 2.0,
        .reciprocal_space = 2.5,
    };

    libewald::TensorField<double, 3> positions(2);
    positions(0, 0) = 0.25;
    positions(0, 1) = 0.10;
    positions(1, 0) = 1.75;
    positions(1, 1) = 2.20;

    libewald::TensorField<double, 3> dipoles(2);
    dipoles(0, 0) = 1.0;
    dipoles(0, 1) = 0.2;
    dipoles(0, 2) = -0.4;
    dipoles(1, 0) = -0.3;
    dipoles(1, 1) = 0.8;
    dipoles(1, 2) = 0.5;

    libewald::TensorField<double> charges(2);
    charges(0) = 1.0;
    charges(1) = -0.7;

    // Prepare plans, scratch storage, and outputs once, before the evaluation loop.
    const libewald::OpenMPExecutor       executor;
    const libewald::AllPairsNeighborList neighbors(positions.size());
    const libewald::EwaldPlan potential_plan(cell, libewald::CoulombPotentialKernel(0.8), cutoffs);
    libewald::EwaldWorkspace<libewald::CoulombPotentialKernel> potential_workspace(
        positions.size(), executor.concurrency());
    libewald::TensorField<double> charge_potential(positions.size());

    const libewald::EwaldPlan charge_field_plan(
        cell, libewald::CoulombFieldKernel<0>(0.8), cutoffs);
    libewald::EwaldWorkspace<libewald::CoulombFieldKernel<0>> charge_field_workspace(
        positions.size(), executor.concurrency());
    libewald::TensorField<double, 3> charge_field(positions.size());

    const libewald::EwaldPlan charge_gradient_plan(
        cell, libewald::CoulombFieldGradientKernel(0.8), cutoffs);
    libewald::EwaldWorkspace<libewald::CoulombFieldGradientKernel> charge_gradient_workspace(
        positions.size(), executor.concurrency());
    libewald::TensorField<double, 3, 3> charge_field_gradients(positions.size());

    const libewald::EwaldPlan dipole_field_plan(cell, libewald::DipoleFieldKernel(0.8), cutoffs);
    libewald::EwaldWorkspace<libewald::DipoleFieldKernel> dipole_field_workspace(
        positions.size(), executor.concurrency());
    libewald::TensorField<double, 3> dipole_field(positions.size());

    const libewald::EwaldPlan dipole_gradient_plan(
        cell, libewald::DipoleFieldGradientKernel(0.8), cutoffs);
    libewald::EwaldWorkspace<libewald::DipoleFieldGradientKernel> dipole_gradient_workspace(
        positions.size(), executor.concurrency());
    libewald::TensorField<double, 3, 3> dipole_field_gradients(positions.size());

    const auto charge_context = charge_field_zero_mode_context(cell, positions, charges);
    const auto dipole_context = dipole_zero_mode_context(cell, dipoles);
    libewald::evaluate_into(potential_plan,
                            positions,
                            charges,
                            charge_potential.view(),
                            {},
                            potential_workspace,
                            neighbors,
                            executor);
    libewald::evaluate_into(charge_field_plan,
                            positions,
                            charges,
                            charge_field.view(),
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
                            dipole_field.view(),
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
                                charge_potential.view(),
                                {},
                                potential_workspace,
                                neighbors,
                                executor);
        libewald::evaluate_into(charge_field_plan,
                                points,
                                charges,
                                charge_field.view(),
                                charge_field_zero_mode_context(cell, points, charges),
                                charge_field_workspace,
                                neighbors,
                                executor);
        libewald::evaluate_into(dipole_field_plan,
                                points,
                                moments,
                                dipole_field.view(),
                                dipole_zero_mode_context(cell, moments),
                                dipole_field_workspace,
                                neighbors,
                                executor);
        double energy = 0.0;
        for (std::size_t particle = 0; particle < moments.size(); ++particle)
        {
            energy += 0.5 * libewald::charge_energy(charges(particle), charge_potential(particle));
            // Count charge-dipole pairs once, and identical-source pairs with 1/2.
            energy += libewald::multipole_energy(moments[particle], charge_field[particle]);
            energy += 0.5 * libewald::multipole_energy(moments[particle], dipole_field[particle]);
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
                charge_field(particle, component) + dipole_field(particle, component);
            for (std::size_t derivative = 0; derivative < 3; ++derivative)
            {
                field_gradient(component, derivative) =
                    charge_field_gradients(particle, component, derivative) +
                    dipole_field_gradients(particle, component, derivative);
            }
        }

        const double charge_energy =
            libewald::charge_energy(charges(particle), charge_potential(particle));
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
}
