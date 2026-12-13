#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/strain.hpp>
#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
#endif
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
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
    libewald::TensorField<double, 3, 3>    charge_gradient, dipole_gradient, potential_strain;
    libewald::TensorField<double, 3, 3, 3> charge_strain, dipole_strain;

    explicit MixedFields(std::size_t n)
        : potential(n),
          charge_field(n),
          dipole_field(n),
          charge_gradient(n),
          dipole_gradient(n),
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

/** @brief Exercise the same prepared-list workflow for direct Ewald and PME. */
template <class ChargePlan, class DipolePlan>
auto run(const char*                             method,
         ChargePlan&                             charge_plan,
         DipolePlan&                             dipole_plan,
         const libewald::PeriodicCell<>&         cell,
         const libewald::TensorField<double, 3>& positions,
         const libewald::TensorField<double>&    charges,
         const libewald::TensorField<double, 3>& dipoles,
         const libewald::OpenMPExecutor&         executor)
{
    MixedFields                          fields(positions.size());
    const libewald::AllPairsNeighborList neighbors(positions.size());
    auto                                 charge_workspace = charge_plan.make_workspace(executor);
    auto                                 dipole_workspace = dipole_plan.make_workspace(executor);
    const auto                           evaluate =
        [&](const auto& current_cell, const auto& points, const auto& moments, double eps)
    {
        const auto qc = charge_field_zero_mode_context(current_cell, points, charges, eps);
        const auto mc = dipole_zero_mode_context(current_cell, moments, eps);
        // Outputs follow the kernel order; contexts are borrowed for this call.
        const std::array charge_outputs{
            libewald::FieldOutput<double>{fields.potential.view(), {}},
            libewald::FieldOutput<double>{fields.charge_field.view(), qc},
            libewald::FieldOutput<double>{fields.charge_gradient.view(), qc},
            libewald::FieldOutput<double>{fields.potential_strain.view(), {}},
            libewald::FieldOutput<double>{fields.charge_strain.view(), qc}};
        const std::array dipole_outputs{
            libewald::FieldOutput<double>{fields.dipole_field.view(), mc},
            libewald::FieldOutput<double>{fields.dipole_gradient.view(), mc},
            libewald::FieldOutput<double>{fields.dipole_strain.view(), mc}};
        charge_plan.evaluate_into(
            points.view(), charges.view(), charge_outputs, charge_workspace, neighbors, executor);
        dipole_plan.evaluate_into(
            points.view(), moments.view(), dipole_outputs, dipole_workspace, neighbors, executor);
        // Convert potential derivatives to electric fields and their responses.
        const auto electric = [](auto& values)
        {
            for (std::size_t i = 0;
                 i < values.size() * std::remove_reference_t<decltype(values)>::tensor_size;
                 ++i)
                values.data()[i] = -values.data()[i];
        };
        electric(fields.charge_field);
        electric(fields.charge_gradient);
        electric(fields.charge_strain);
        electric(fields.dipole_field);
        electric(fields.dipole_gradient);
        electric(fields.dipole_strain);
        return contract_fields(fields, charges, moments, qc);
    };
    const auto energy = [&](const auto& points, const auto& moments)
    {
        const auto result =
            evaluate(cell, points, moments, std::numeric_limits<double>::infinity());
        return result.energy[0] + result.energy[1] + result.energy[2];
    };
    const double total_energy = energy(positions, dipoles);
    // These are derivatives of the full mixed energy, not half-weighted local energies.
    std::array<libewald::Tensor<double, 3>, 2> forces, torques, source_gradients;
    for (std::size_t i = 0; i < positions.size(); ++i)
    {
        libewald::Tensor<double, 3> field;
        for (std::size_t a = 0; a < 3; ++a)
        {
            field(a)               = fields.charge_field(i, a) + fields.dipole_field(i, a);
            forces[i](a)           = charges(i) * field(a);
            source_gradients[i](a) = -field(a);
            for (std::size_t c = 0; c < 3; ++c)
                forces[i](a) += dipoles(i, c) *
                                (fields.charge_gradient(i, c, a) + fields.dipole_gradient(i, c, a));
        }
        torques[i] = cross_product(dipoles[i], field);
        std::cout << method << ", particle " << i << ":\n";
        print_vector("force", forces[i]);
        print_vector("torque", torques[i]);
        print_vector("dipole source gradient", source_gradients[i]);
    }
    constexpr double h  = 1.e-5;
    auto             pp = positions, pm = positions;
    pp(0, 0) += h;
    pm(0, 0) -= h;
    const auto force_fd = -(energy(pp, dipoles) - energy(pm, dipoles)) / (2 * h);
    auto       mp = dipoles, mm = dipoles;
    rotate_dipole_about_z(mp, 0, h);
    rotate_dipole_about_z(mm, 0, -h);
    const auto torque_fd = -(energy(positions, mp) - energy(positions, mm)) / (2 * h);
    mp                   = dipoles;
    mm                   = dipoles;
    mp(0, 0) += h;
    mm(0, 0) -= h;
    const auto source_fd = (energy(positions, mp) - energy(positions, mm)) / (2 * h);
    // Spectral PME forces approximate the derivative of the interpolated energy;
    // its small mesh error is checked separately from direct finite differences.
    const double tolerance = std::string(method) == "direct" ? 1.e-8 : 2.e-6;
    require_close(forces[0](0), force_fd, tolerance, "Force");
    require_close(torques[0](2), torque_fd, tolerance, "Torque");
    require_close(source_gradients[0](0), source_fd, tolerance, "Source gradient");
    std::cout << "  total energy = " << total_energy << '\n'
              << "  FD errors (force, torque, source) = " << std::abs(forces[0](0) - force_fd)
              << ", " << std::abs(torques[0](2) - torque_fd) << ", "
              << std::abs(source_gradients[0](0) - source_fd) << '\n';

    return validate_virials(method,
                            cell,
                            positions,
                            charges,
                            dipoles,
                            [&](const auto& current_cell, const auto& points, double eps)
                            {
                                charge_plan.update_cell(current_cell, executor);
                                dipole_plan.update_cell(current_cell, executor);
                                // Geometry changes invalidate scratch. Rebuild explicitly.
                                charge_workspace = charge_plan.make_workspace(executor);
                                dipole_workspace = dipole_plan.make_workspace(executor);
                                return evaluate(current_cell, points, dipoles, eps);
                            });
}

int main()
{
    const auto                       cell = example_cell();
    const libewald::OpenMPExecutor   executor(2);
    libewald::TensorField<double, 3> positions(2), dipoles(2);
    libewald::TensorField<double>    charges(2);
    const double                     points[2][3]{{.25, .10, .15}, {1.35, 1.20, .6}};
    const double                     moments[2][3]{{1., .2, -.4}, {-.3, .8, .5}};
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t a = 0; a < 3; ++a)
        {
            positions(i, a) = points[i][a];
            dipoles(i, a)   = moments[i][a];
        }
    charges(0) = 1.;
    charges(1) = -1.;
    const libewald::CoulombPotentialKernel<>       potential(.8);
    const libewald::CartesianMultipoleKernel<0, 1> charge(.8);
    const libewald::CartesianMultipoleKernel<1, 1> dipole(.8);
    // Each list shares a source shape. Fields, spatial derivatives and cell
    // responses reuse structure factors / the source FFT within that list.
    const std::vector<libewald::FieldKernel<>> charge_kernels{
        potential,
        charge,
        libewald::CartesianMultipoleKernel<0, 2>(.8),
        libewald::StrainDerivativeKernel{potential},
        libewald::StrainDerivativeKernel{charge}};
    const std::vector<libewald::FieldKernel<>> dipole_kernels{
        dipole,
        libewald::CartesianMultipoleKernel<1, 2>(.8),
        libewald::StrainDerivativeKernel{dipole}};
    const libewald::EwaldCutoffs<> cutoffs{2., 2.5};
    libewald::PreparedPlan         charge_plan(cell, cutoffs, charge_kernels, executor);
    libewald::PreparedPlan         dipole_plan(cell, cutoffs, dipole_kernels, executor);
    std::cout << std::scientific << std::setprecision(12);
    const auto direct =
        run("direct", charge_plan, dipole_plan, cell, positions, charges, dipoles, executor);
#ifdef LIBEWALD_HAS_FFTW
    const libewald::ParticleMeshParameters<> parameters{{24, 24, 24}, 2.5, 2.};
    libewald::PreparedPlan                   charge_mesh(cell,
                                                         parameters,
                                                         charge_kernels,
                                                         libewald::FftwBackend<>(1),
                                                         libewald::DynamicBSplineInterpolation<>(6),
                                                         executor);
    libewald::PreparedPlan                   dipole_mesh(cell,
                                                         parameters,
                                                         dipole_kernels,
                                                         libewald::FftwBackend<>(1),
                                                         libewald::DynamicBSplineInterpolation<>(6),
                                                         executor);
    const auto                               mesh =
        run("PME", charge_mesh, dipole_mesh, cell, positions, charges, dipoles, executor);
    for (std::size_t boundary = 0; boundary < 2; ++boundary)
        for (std::size_t sector = 0; sector < 3; ++sector)
        {
            require_close(mesh[boundary].energy[sector],
                          direct[boundary].energy[sector],
                          2.e-6,
                          "PME/direct energy");
            for (std::size_t a = 0; a < 3; ++a)
                for (std::size_t b = 0; b < 3; ++b)
                    require_close(mesh[boundary].virial[sector](a, b),
                                  direct[boundary].virial[sector](a, b),
                                  2.e-6,
                                  "PME/direct virial");
        }
#endif
}
