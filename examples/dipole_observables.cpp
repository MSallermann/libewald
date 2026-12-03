#include <cmath>
#include <iomanip>
#include <iostream>
#include <libewald/ewald_sum.hpp>
#include <libewald/kernels/coulomb_field.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/dipole_field.hpp>
#include <libewald/multipole_observables.hpp>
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

double total_mixed_energy(const libewald::PeriodicCell&           cell,
                          const libewald::TensorField<double, 3>& positions,
                          const libewald::TensorField<double>&    charges,
                          const libewald::TensorField<double, 3>& dipoles,
                          libewald::EwaldCutoffs                  cutoffs)
{
    const libewald::CoulombPotentialKernel potential_kernel(0.8);
    const libewald::CoulombFieldKernel<0>  charge_field_kernel(0.8);
    const libewald::DipoleFieldKernel      dipole_field_kernel(0.8);

    const libewald::CoulombPotentialKernel::zero_mode_context_type charge_potential_context;
    const auto charge_field_context = charge_field_zero_mode_context(cell, positions, charges);
    const auto dipole_field_context = dipole_zero_mode_context(cell, dipoles);

    const auto charge_potential = libewald::ewald_sum(
        cell, potential_kernel, positions, charges, cutoffs, charge_potential_context);
    const auto charge_field = libewald::ewald_sum(
        cell, charge_field_kernel, positions, charges, cutoffs, charge_field_context);
    const auto dipole_field = libewald::ewald_sum(
        cell, dipole_field_kernel, positions, dipoles, cutoffs, dipole_field_context);

    double energy = 0.0;
    for (std::size_t particle = 0; particle < dipoles.size(); ++particle)
    {
        energy += 0.5 * libewald::charge_energy(charges(particle), charge_potential(particle));
        // Charge-dipole pairs are represented once by the dipole in the charge field.
        energy += libewald::dipole_energy(dipoles[particle], charge_field[particle]);
        // Dipole-dipole pairs occur twice in the sum over local fields.
        energy += 0.5 * libewald::dipole_energy(dipoles[particle], dipole_field[particle]);
    }
    return energy;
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

    const libewald::CoulombPotentialKernel     potential_kernel(0.8);
    const libewald::CoulombFieldKernel<0>      charge_field_kernel(0.8);
    const libewald::CoulombFieldGradientKernel charge_field_gradient_kernel(0.8);
    const libewald::DipoleFieldKernel          dipole_field_kernel(0.8);
    const libewald::DipoleFieldGradientKernel  dipole_field_gradient_kernel(0.8);

    const libewald::CoulombPotentialKernel::zero_mode_context_type charge_potential_context;
    const auto charge_field_context = charge_field_zero_mode_context(cell, positions, charges);
    const auto dipole_field_context = dipole_zero_mode_context(cell, dipoles);
    const auto charge_potential     = libewald::ewald_sum(
        cell, potential_kernel, positions, charges, cutoffs, charge_potential_context);
    const auto charge_field = libewald::ewald_sum(
        cell, charge_field_kernel, positions, charges, cutoffs, charge_field_context);
    const auto charge_field_gradients = libewald::ewald_sum(
        cell, charge_field_gradient_kernel, positions, charges, cutoffs, charge_field_context);
    const auto dipole_field = libewald::ewald_sum(
        cell, dipole_field_kernel, positions, dipoles, cutoffs, dipole_field_context);
    const auto dipole_field_gradients = libewald::ewald_sum(
        cell, dipole_field_gradient_kernel, positions, dipoles, cutoffs, dipole_field_context);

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
        const double dipole_energy = libewald::dipole_energy(dipoles[particle], electric_field);
        const auto   charge_force_value = libewald::charge_force(charges(particle), electric_field);
        const auto   dipole_force_value = libewald::dipole_force(dipoles[particle], field_gradient);
        libewald::Tensor<double, 3> total_force;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            total_force(axis) = charge_force_value(axis) + dipole_force_value(axis);
        }
        const auto torque = cross_product(dipoles[particle], electric_field);

        std::cout << "particle " << particle << ":\n";
        std::cout << "  charge energy = " << charge_energy << "\n";
        std::cout << "  local dipole energy = " << dipole_energy << "\n";
        print_vector("force", total_force);
        print_vector("torque", torque);
    }

    const double     total_energy = total_mixed_energy(cell, positions, charges, dipoles, cutoffs);
    constexpr double finite_difference_step = 1.0e-5;
    auto             displaced_plus         = positions;
    auto             displaced_minus        = positions;
    displaced_plus(0, 0) += finite_difference_step;
    displaced_minus(0, 0) -= finite_difference_step;
    const double finite_difference_force =
        -(total_mixed_energy(cell, displaced_plus, charges, dipoles, cutoffs) -
          total_mixed_energy(cell, displaced_minus, charges, dipoles, cutoffs)) /
        (2.0 * finite_difference_step);

    auto rotated_plus  = dipoles;
    auto rotated_minus = dipoles;
    rotate_dipole_about_z(rotated_plus, 0, finite_difference_step);
    rotate_dipole_about_z(rotated_minus, 0, -finite_difference_step);
    const double finite_difference_torque =
        -(total_mixed_energy(cell, positions, charges, rotated_plus, cutoffs) -
          total_mixed_energy(cell, positions, charges, rotated_minus, cutoffs)) /
        (2.0 * finite_difference_step);

    libewald::Tensor<double, 3, 3> total_field_gradient;
    for (std::size_t component = 0; component < 3; ++component)
    {
        for (std::size_t derivative = 0; derivative < 3; ++derivative)
        {
            total_field_gradient(component, derivative) =
                charge_field_gradients(0, component, derivative) +
                dipole_field_gradients(0, component, derivative);
        }
    }
    libewald::Tensor<double, 3> total_electric_field;
    for (std::size_t component = 0; component < 3; ++component)
    {
        total_electric_field(component) = charge_field(0, component) + dipole_field(0, component);
    }
    const auto   analytic_charge_force = libewald::charge_force(charges(0), total_electric_field);
    const auto   analytic_dipole_force = libewald::dipole_force(dipoles[0], total_field_gradient);
    const double analytic_force        = analytic_charge_force(0) + analytic_dipole_force(0);
    const auto   analytic_torque       = cross_product(dipoles[0], total_electric_field);
    std::cout << "total energy = " << total_energy << "\n";
    std::cout << "particle 0 x force: analytic = " << analytic_force
              << ", finite difference = " << finite_difference_force << "\n";
    std::cout << "particle 0 z torque: analytic = " << analytic_torque(2)
              << ", finite difference = " << finite_difference_torque << "\n";
}
