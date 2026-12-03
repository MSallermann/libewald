#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/direct.hpp>
#include <libewald/execution.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/dipole_field.hpp>
#include <libewald/kernels/quadrupole_field.hpp>
#include <libewald/kernels/yukawa.hpp>
#include <libewald/neighbor_list.hpp>
#include <libewald/virial.hpp>

#include "evaluate_reference.hpp"

namespace
{
libewald::PeriodicCell test_cell()
{
    libewald::PeriodicCell::matrix_type lattice;
    lattice(0, 0) = 2.0;
    lattice(1, 1) = 3.0;
    lattice(2, 2) = 4.0;
    return libewald::PeriodicCell(lattice);
}

TEST_CASE("Quadrupole periodic virial agrees with a cell-strain finite difference",
          "[periodic_virial]")
{
    libewald::PeriodicCell::matrix_type lattice;
    lattice(0, 0) = 5.0;
    lattice(1, 1) = 5.5;
    lattice(2, 2) = 6.0;
    const libewald::PeriodicCell cell(lattice);

    libewald::TensorField<double, 3> positions(2);
    positions(0, 0) = 0.4;
    positions(0, 1) = 0.8;
    positions(0, 2) = 1.2;
    positions(1, 0) = 2.1;
    positions(1, 1) = 2.7;
    positions(1, 2) = 3.4;

    libewald::TensorField<double, 3, 3> quadrupoles(2);
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            quadrupoles(0, row, column) =
                0.1 * static_cast<double>(row + 1) - 0.04 * static_cast<double>(column);
            quadrupoles(1, row, column) =
                -0.07 * static_cast<double>(row + 1) + 0.03 * static_cast<double>(column + 1);
        }
    }

    const libewald::QuadrupoleFieldGradientKernel kernel(0.7);
    const libewald::MultipoleKernel<2, 2, libewald::MultipoleKernelConvention::raw_derivative>
                                             gradient_kernel(0.7);
    constexpr libewald::EwaldCutoffs         cutoffs{2.5, 4.0};
    const libewald::EwaldPlan                plan(cell, kernel, cutoffs);
    const libewald::MultipoleZeroModeContext context{};
    const libewald::AllPairsNeighborList     neighbors(positions.size());
    const libewald::SerialExecutor           executor;

    const auto analytic = libewald::periodic_virial(
        plan, gradient_kernel, positions, quadrupoles, context, neighbors, executor);
    const auto energy = [&](const libewald::PeriodicCell&           strained_cell,
                            const libewald::TensorField<double, 3>& strained_positions)
    {
        const auto field = test_support::direct(
            strained_cell, kernel, strained_positions, quadrupoles, cutoffs, context);
        double value = 0.0;
        for (std::size_t particle = 0; particle < quadrupoles.size(); ++particle)
        {
            value += 0.5 * libewald::multipole_energy(quadrupoles[particle], field[particle]);
        }
        return value;
    };
    const auto finite_difference =
        libewald::periodic_virial_finite_difference(cell, positions, energy, 1.0e-5);

    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            REQUIRE(analytic(row, column) ==
                    Catch::Approx(finite_difference(row, column)).margin(2.0e-5));
        }
    }
}
}  // namespace

TEST_CASE("Periodic virial differentiates cell strain at fixed fractional positions",
          "[periodic_virial]")
{
    const auto                       cell = test_cell();
    libewald::TensorField<double, 3> positions(1);
    positions(0, 0) = 0.5;
    positions(0, 1) = 1.0;
    positions(0, 2) = 2.0;

    const auto energy = [](const libewald::PeriodicCell&           strained_cell,
                           const libewald::TensorField<double, 3>& strained_positions)
    {
        const auto position = strained_positions[0];
        double     value    = 0.0;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            value += 0.5 * position(axis) * position(axis);
        }
        return value + 0.25 * strained_cell.volume();
    };

    const auto virial =
        libewald::periodic_virial_finite_difference(cell, positions, energy, 1.0e-6);
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            const double expected = -positions(0, row) * positions(0, column) -
                                    (row == column ? 0.25 * cell.volume() : 0.0);
            REQUIRE(virial(row, column) == Catch::Approx(expected).margin(1.0e-8));
        }
    }
}

TEST_CASE("Periodic virial rejects an invalid finite-difference step", "[periodic_virial]")
{
    const auto                       cell = test_cell();
    libewald::TensorField<double, 3> positions;
    const auto energy = [](const libewald::PeriodicCell&, const libewald::TensorField<double, 3>&)
    { return 0.0; };

    REQUIRE_THROWS_AS(libewald::periodic_virial_finite_difference(cell, positions, energy, 0.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(libewald::periodic_virial_finite_difference(cell, positions, energy, -1.0),
                      std::invalid_argument);
}

TEST_CASE("Coulomb periodic virial agrees with a cell-strain finite difference",
          "[periodic_virial]")
{
    libewald::PeriodicCell::matrix_type lattice;
    lattice(0, 0) = 5.0;
    lattice(1, 1) = 5.5;
    lattice(2, 2) = 6.0;
    const libewald::PeriodicCell cell(lattice);

    libewald::TensorField<double, 3> positions(2);
    positions(0, 0) = 0.4;
    positions(0, 1) = 0.8;
    positions(0, 2) = 1.2;
    positions(1, 0) = 2.1;
    positions(1, 1) = 2.7;
    positions(1, 2) = 3.4;

    libewald::TensorField<double> charges(2);
    charges(0) = 1.0;
    charges(1) = -1.0;

    const libewald::CoulombPotentialKernel                         kernel(0.7);
    constexpr libewald::EwaldCutoffs                               cutoffs{2.5, 4.0};
    const libewald::EwaldPlan                                      plan(cell, kernel, cutoffs);
    const libewald::CoulombPotentialKernel::zero_mode_context_type context;
    const libewald::AllPairsNeighborList                           neighbors(positions.size());
    const libewald::SerialExecutor                                 executor;

    const auto analytic =
        libewald::periodic_virial(plan, positions, charges, context, neighbors, executor);
    const auto energy = [&](const libewald::PeriodicCell&           strained_cell,
                            const libewald::TensorField<double, 3>& strained_positions)
    {
        const auto potential = test_support::direct(
            strained_cell, kernel, strained_positions, charges, cutoffs, context);
        double value = 0.0;
        for (std::size_t particle = 0; particle < charges.size(); ++particle)
        {
            value += 0.5 * charges(particle) * potential(particle);
        }
        return value;
    };
    const auto finite_difference =
        libewald::periodic_virial_finite_difference(cell, positions, energy, 1.0e-5);

    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            REQUIRE(analytic(row, column) ==
                    Catch::Approx(finite_difference(row, column)).margin(2.0e-5));
        }
    }
}

TEST_CASE("Yukawa periodic virial agrees with a cell-strain finite difference", "[periodic_virial]")
{
    libewald::PeriodicCell::matrix_type lattice;
    lattice(0, 0) = 5.0;
    lattice(1, 1) = 5.5;
    lattice(2, 2) = 6.0;
    const libewald::PeriodicCell cell(lattice);

    libewald::TensorField<double, 3> positions(2);
    positions(0, 0) = 0.4;
    positions(0, 1) = 0.8;
    positions(0, 2) = 1.2;
    positions(1, 0) = 2.1;
    positions(1, 1) = 2.7;
    positions(1, 2) = 3.4;

    libewald::TensorField<double> charges(2);
    charges(0) = 1.0;
    charges(1) = -0.5;

    const libewald::YukawaChargeKernel                         kernel(0.7, 0.6);
    constexpr libewald::EwaldCutoffs                           cutoffs{2.5, 4.0};
    const libewald::EwaldPlan                                  plan(cell, kernel, cutoffs);
    const libewald::YukawaChargeKernel::zero_mode_context_type context{
        .total_charge = charges(0) + charges(1),
        .volume       = cell.volume(),
    };
    const libewald::AllPairsNeighborList neighbors(positions.size());
    const libewald::SerialExecutor       executor;

    const auto analytic =
        libewald::periodic_virial(plan, positions, charges, context, neighbors, executor);
    const auto energy = [&](const libewald::PeriodicCell&           strained_cell,
                            const libewald::TensorField<double, 3>& strained_positions)
    {
        const libewald::YukawaChargeKernel::zero_mode_context_type strained_context{
            .total_charge = charges(0) + charges(1),
            .volume       = strained_cell.volume(),
        };
        const auto potential = test_support::direct(
            strained_cell, kernel, strained_positions, charges, cutoffs, strained_context);
        double value = 0.0;
        for (std::size_t particle = 0; particle < charges.size(); ++particle)
        {
            value += 0.5 * charges(particle) * potential(particle);
        }
        return value;
    };
    const auto finite_difference =
        libewald::periodic_virial_finite_difference(cell, positions, energy, 1.0e-5);

    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            REQUIRE(analytic(row, column) ==
                    Catch::Approx(finite_difference(row, column)).margin(2.0e-5));
        }
    }
}

TEST_CASE("Dipole periodic virial agrees with a cell-strain finite difference", "[periodic_virial]")
{
    libewald::PeriodicCell::matrix_type lattice;
    lattice(0, 0) = 5.0;
    lattice(1, 1) = 5.5;
    lattice(2, 2) = 6.0;
    const libewald::PeriodicCell cell(lattice);

    libewald::TensorField<double, 3> positions(2);
    positions(0, 0) = 0.4;
    positions(0, 1) = 0.8;
    positions(0, 2) = 1.2;
    positions(1, 0) = 2.1;
    positions(1, 1) = 2.7;
    positions(1, 2) = 3.4;

    libewald::TensorField<double, 3> dipoles(2);
    dipoles(0, 0) = 0.7;
    dipoles(0, 1) = -0.2;
    dipoles(0, 2) = 0.4;
    dipoles(1, 0) = -0.3;
    dipoles(1, 1) = 0.5;
    dipoles(1, 2) = 0.6;

    const libewald::DipoleFieldKernel                   kernel(0.7);
    const libewald::DipoleFieldGradientKernel           gradient_kernel(0.7);
    constexpr libewald::EwaldCutoffs                    cutoffs{2.5, 4.0};
    const libewald::EwaldPlan                           plan(cell, kernel, cutoffs);
    libewald::DipoleFieldKernel::zero_mode_context_type context;
    context.volume                = cell.volume();
    context.external_permittivity = 1.0;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        context.total_dipole(axis) = dipoles(0, axis) + dipoles(1, axis);
    }
    const libewald::AllPairsNeighborList neighbors(positions.size());
    const libewald::SerialExecutor       executor;

    const auto analytic = libewald::periodic_virial(
        plan, gradient_kernel, positions, dipoles, context, neighbors, executor);
    const auto energy = [&](const libewald::PeriodicCell&           strained_cell,
                            const libewald::TensorField<double, 3>& strained_positions)
    {
        libewald::DipoleFieldKernel::zero_mode_context_type strained_context;
        strained_context.volume                = strained_cell.volume();
        strained_context.external_permittivity = 1.0;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            strained_context.total_dipole(axis) = context.total_dipole(axis);
        }
        const auto field = test_support::direct(
            strained_cell, kernel, strained_positions, dipoles, cutoffs, strained_context);
        double value = 0.0;
        for (std::size_t particle = 0; particle < dipoles.size(); ++particle)
        {
            value += 0.5 * libewald::multipole_energy(dipoles[particle], field[particle]);
        }
        return value;
    };
    const auto finite_difference =
        libewald::periodic_virial_finite_difference(cell, positions, energy, 1.0e-5);

    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            REQUIRE(analytic(row, column) ==
                    Catch::Approx(finite_difference(row, column)).margin(2.0e-5));
        }
    }
}
