#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald_sum.hpp>
#include <libewald/execution.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/dipole_field.hpp>
#include <libewald/kernels/quadrupole_field.hpp>
#include <libewald/multipole_observables.hpp>
#include <libewald/neighbor_list.hpp>
#include <libewald/particle_mesh_ewald_sum.hpp>
#include <libewald/periodic_virial.hpp>
#include <numbers>

namespace
{
libewald::PeriodicCell particle_mesh_ewald_cell()
{
    libewald::PeriodicCell::matrix_type lattice;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        lattice(axis, axis) = 2.0 * std::numbers::pi;
    }
    return libewald::PeriodicCell(lattice);
}

libewald::PeriodicCell triclinic_particle_mesh_cell()
{
    libewald::PeriodicCell::matrix_type lattice;
    lattice(0, 0) = 2.0 * std::numbers::pi;
    lattice(1, 0) = 0.25;
    lattice(2, 0) = 0.15;
    lattice(0, 1) = 0.65;
    lattice(1, 1) = 2.0 * std::numbers::pi;
    lattice(2, 1) = 0.35;
    lattice(0, 2) = 0.30;
    lattice(1, 2) = 0.55;
    lattice(2, 2) = 2.0 * std::numbers::pi;
    return libewald::PeriodicCell(lattice);
}

class UnitWindowTrilinearInterpolation : public libewald::TrilinearMeshInterpolation
{
   public:
    [[nodiscard]] double fourier_window(libewald::GridFrequency,
                                        const libewald::GridShape&) const noexcept
    {
        return 1.0;
    }
};

}  // namespace

TEST_CASE("Complete particle-mesh Ewald sum matches direct modes for grid-aligned particles",
          "[particle_mesh_ewald_sum]")
{
    const auto                             cell = particle_mesh_ewald_cell();
    const libewald::CoulombPotentialKernel kernel(0.7);
    libewald::TensorField<double, 3>       positions(2);
    positions(1, 0) = 2.0 * std::numbers::pi / 5.0;
    libewald::TensorField<double> charges(2);
    charges(0) = 1.0;
    charges(1) = -1.0;
    constexpr libewald::EwaldCutoffs cutoffs{
        .real_space       = 2.0,
        .reciprocal_space = 1.01,
    };
    const libewald::CoulombPotentialKernel::zero_mode_context_type zero_mode_context;
    const libewald::OpenMPExecutor                                 parallel(2);
    const libewald::AllPairsNeighborList                           all_pairs(positions.size());

    const libewald::ParticleMeshPlan plan(cell,
                                          kernel,
                                          libewald::ParticleMeshParameters{
                                              .grid                    = {.x = 5, .y = 5, .z = 5},
                                              .reciprocal_space_cutoff = cutoffs.reciprocal_space,
                                          },
                                          libewald::FftwBackend{parallel.concurrency()},
                                          UnitWindowTrilinearInterpolation{});
    libewald::ParticleMeshWorkspace  workspace(plan);
    libewald::TensorField<double>    mesh_result(positions.size());
    libewald::particle_mesh_ewald_sum_into(plan,
                                           cutoffs.real_space,
                                           positions,
                                           charges,
                                           mesh_result.view(),
                                           zero_mode_context,
                                           workspace,
                                           all_pairs,
                                           libewald::SerialExecutor{});

    const auto direct_result =
        libewald::ewald_sum(cell, kernel, positions, charges, cutoffs, zero_mode_context);
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        REQUIRE(mesh_result(particle) == Catch::Approx(direct_result(particle)).margin(1.0e-12));
    }

    const auto mesh_virial = libewald::particle_mesh_periodic_virial(plan,
                                                                     cutoffs.real_space,
                                                                     positions,
                                                                     charges,
                                                                     zero_mode_context,
                                                                     workspace,
                                                                     all_pairs,
                                                                     libewald::SerialExecutor{});
    const libewald::EwaldPlan<libewald::CoulombPotentialKernel> direct_plan(cell, kernel, cutoffs);
    const auto direct_virial = libewald::periodic_virial(
        direct_plan, positions, charges, zero_mode_context, all_pairs, libewald::SerialExecutor{});
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            REQUIRE(mesh_virial(row, column) ==
                    Catch::Approx(direct_virial(row, column)).margin(1.0e-12));
        }
    }

    libewald::VerletNeighborList neighbors;
    neighbors.rebuild(cell, positions, cutoffs.real_space, 0.5, parallel);
    libewald::ParticleMeshWorkspace neighbor_workspace(plan);
    libewald::TensorField<double>   neighbor_result(positions.size());
    libewald::particle_mesh_ewald_sum_into(plan,
                                           cutoffs.real_space,
                                           positions,
                                           charges,
                                           neighbor_result.view(),
                                           zero_mode_context,
                                           neighbor_workspace,
                                           neighbors,
                                           libewald::SerialExecutor{});
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        REQUIRE(neighbor_result(particle) == Catch::Approx(mesh_result(particle)).margin(1.0e-12));
    }

    libewald::ParticleMeshWorkspace parallel_workspace(plan, parallel.concurrency());
    libewald::TensorField<double>   parallel_result(positions.size());
    libewald::particle_mesh_ewald_sum_into(plan,
                                           cutoffs.real_space,
                                           positions,
                                           charges,
                                           parallel_result.view(),
                                           zero_mode_context,
                                           parallel_workspace,
                                           all_pairs,
                                           parallel);
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        REQUIRE(parallel_result(particle) == Catch::Approx(mesh_result(particle)).margin(1.0e-12));
    }
}

TEST_CASE("Allocating particle-mesh Ewald entry point uses cubic B-splines by default",
          "[particle_mesh_ewald_sum]")
{
    const auto                             cell = particle_mesh_ewald_cell();
    const libewald::CoulombPotentialKernel kernel(0.7);
    libewald::TensorField<double, 3>       positions(2);
    positions(1, 0) = 2.0 * std::numbers::pi / 5.0;
    libewald::TensorField<double> charges(2);
    charges(0) = 1.0;
    charges(1) = -1.0;
    constexpr libewald::EwaldCutoffs cutoffs{
        .real_space       = 2.0,
        .reciprocal_space = 1.01,
    };
    constexpr libewald::GridShape                                  grid{.x = 5, .y = 5, .z = 5};
    const libewald::CoulombPotentialKernel::zero_mode_context_type zero_mode_context;

    const auto allocating_result = libewald::particle_mesh_ewald_sum(cell,
                                                                     kernel,
                                                                     positions,
                                                                     charges,
                                                                     cutoffs,
                                                                     grid,
                                                                     zero_mode_context,
                                                                     libewald::FftwBackend{});

    const libewald::ParticleMeshPlan plan(cell,
                                          kernel,
                                          libewald::ParticleMeshParameters{
                                              .grid                    = grid,
                                              .reciprocal_space_cutoff = cutoffs.reciprocal_space,
                                          },
                                          libewald::FftwBackend{},
                                          libewald::CubicBSplineMeshInterpolation{});
    libewald::ParticleMeshWorkspace  workspace(plan);
    libewald::TensorField<double>    prepared_result(positions.size());
    const libewald::AllPairsNeighborList all_pairs(positions.size());
    libewald::particle_mesh_ewald_sum_into(plan,
                                           cutoffs.real_space,
                                           positions,
                                           charges,
                                           prepared_result.view(),
                                           zero_mode_context,
                                           workspace,
                                           all_pairs,
                                           libewald::SerialExecutor{});

    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        REQUIRE(allocating_result(particle) ==
                Catch::Approx(prepared_result(particle)).margin(1.0e-12));
    }
}

TEST_CASE("Particle-mesh virial differentiates the complete dipole energy",
          "[particle_mesh_ewald_sum][periodic_virial]")
{
    const auto                                cell = particle_mesh_ewald_cell();
    const libewald::DipoleFieldKernel         kernel(0.7);
    const libewald::DipoleFieldGradientKernel gradient_kernel(0.7);
    libewald::TensorField<double, 3>          positions(2);
    positions(1, 0) = 2.0 * std::numbers::pi / 5.0;
    libewald::TensorField<double, 3> dipoles(2);
    dipoles(0, 0) = 1.0;
    dipoles(1, 0) = -1.0;
    constexpr libewald::EwaldCutoffs cutoffs{
        .real_space       = 2.0,
        .reciprocal_space = 1.01,
    };
    libewald::MultipoleZeroModeContext zero_mode;
    zero_mode.volume = cell.volume();
    libewald::ParticleMeshPlan      plan(cell,
                                         kernel,
                                         libewald::ParticleMeshParameters{
                                             .grid                    = {.x = 5, .y = 5, .z = 5},
                                             .reciprocal_space_cutoff = cutoffs.reciprocal_space,
                                         },
                                         libewald::FftwBackend{},
                                         UnitWindowTrilinearInterpolation{});
    libewald::ParticleMeshWorkspace workspace(plan);
    const libewald::AllPairsNeighborList neighbors(positions.size());

    const auto mesh_virial = libewald::particle_mesh_periodic_virial_finite_difference(
        plan,
        cutoffs.real_space,
        positions,
        dipoles,
        [&](const libewald::PeriodicCell& strained_cell)
        {
            auto context   = zero_mode;
            context.volume = strained_cell.volume();
            return context;
        },
        workspace,
        neighbors,
        libewald::SerialExecutor{},
        libewald::MultipoleObservableContractions{});

    const auto analytic_mesh_virial =
        libewald::particle_mesh_periodic_virial(plan,
                                                gradient_kernel,
                                                cutoffs.real_space,
                                                positions,
                                                dipoles,
                                                zero_mode,
                                                workspace,
                                                neighbors,
                                                libewald::SerialExecutor{});

    const libewald::EwaldPlan<libewald::DipoleFieldKernel> direct_plan(cell, kernel, cutoffs);
    const auto direct_virial = libewald::periodic_virial(direct_plan,
                                                         gradient_kernel,
                                                         positions,
                                                         dipoles,
                                                         zero_mode,
                                                         neighbors,
                                                         libewald::SerialExecutor{});

    const auto reference = libewald::periodic_virial_finite_difference(
        cell,
        positions,
        [&](const libewald::PeriodicCell&           strained_cell,
            const libewald::TensorField<double, 3>& strained_positions)
        {
            auto context     = zero_mode;
            context.volume   = strained_cell.volume();
            const auto field = libewald::ewald_sum(
                strained_cell, kernel, strained_positions, dipoles, cutoffs, context);
            double energy = 0.0;
            for (std::size_t particle = 0; particle < dipoles.size(); ++particle)
            {
                energy += libewald::multipole_energy(dipoles[particle], field[particle], 0.5);
            }
            return energy;
        });

    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            REQUIRE(mesh_virial(row, column) ==
                    Catch::Approx(reference(row, column)).margin(1.0e-8));
            REQUIRE(analytic_mesh_virial(row, column) ==
                    Catch::Approx(direct_virial(row, column)).margin(1.0e-8));
        }
    }
}

TEST_CASE("Analytical particle-mesh dipole virial agrees with its finite difference",
          "[particle_mesh_ewald_sum][periodic_virial]")
{
    const auto                                cell = triclinic_particle_mesh_cell();
    const libewald::DipoleFieldKernel         kernel(0.7);
    const libewald::DipoleFieldGradientKernel gradient_kernel(0.7);
    libewald::TensorField<double, 3>          positions(3);
    const auto set_position = [&](std::size_t particle, double x, double y, double z)
    {
        libewald::Tensor<double, 3> fractional;
        fractional(0)        = x;
        fractional(1)        = y;
        fractional(2)        = z;
        const auto cartesian = cell.fractional_to_cartesian(fractional);
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            positions(particle, axis) = cartesian(axis);
        }
    };
    set_position(0, 0.137, 0.291, 0.419);
    set_position(1, 0.478, 0.623, 0.752);
    set_position(2, 0.816, 0.184, 0.935);
    libewald::TensorField<double, 3> dipoles(3);
    dipoles(0, 0) = 0.8;
    dipoles(0, 1) = -0.2;
    dipoles(0, 2) = 0.3;
    dipoles(1, 0) = -0.4;
    dipoles(1, 1) = 0.5;
    dipoles(1, 2) = 0.1;
    dipoles(2, 0) = 0.2;
    dipoles(2, 1) = 0.3;
    dipoles(2, 2) = -0.6;
    constexpr libewald::EwaldCutoffs cutoffs{
        .real_space       = 2.0,
        .reciprocal_space = 1.1,
    };
    libewald::MultipoleZeroModeContext zero_mode;
    zero_mode.volume = cell.volume();
    libewald::ParticleMeshPlan      plan(cell,
                                         kernel,
                                         libewald::ParticleMeshParameters{
                                             .grid                    = {.x = 7, .y = 7, .z = 7},
                                             .reciprocal_space_cutoff = cutoffs.reciprocal_space,
                                         },
                                         libewald::FftwBackend{},
                                         libewald::CubicBSplineMeshInterpolation{});
    libewald::ParticleMeshWorkspace workspace(plan);
    const libewald::AllPairsNeighborList neighbors(positions.size());

    const auto analytic = libewald::particle_mesh_periodic_virial(plan,
                                                                  gradient_kernel,
                                                                  cutoffs.real_space,
                                                                  positions,
                                                                  dipoles,
                                                                  zero_mode,
                                                                  workspace,
                                                                  neighbors,
                                                                  libewald::SerialExecutor{});
    const auto finite_difference = libewald::particle_mesh_periodic_virial_finite_difference(
        plan,
        cutoffs.real_space,
        positions,
        dipoles,
        [&](const libewald::PeriodicCell& strained_cell)
        {
            auto context   = zero_mode;
            context.volume = strained_cell.volume();
            return context;
        },
        workspace,
        neighbors,
        libewald::SerialExecutor{},
        libewald::MultipoleObservableContractions{});

    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            REQUIRE(analytic(row, column) ==
                    Catch::Approx(finite_difference(row, column)).margin(2.0e-7));
        }
    }
}

TEST_CASE("Analytical particle-mesh quadrupole virial agrees with its finite difference",
          "[particle_mesh_ewald_sum][periodic_virial]")
{
    const auto                                    cell = triclinic_particle_mesh_cell();
    const libewald::QuadrupoleFieldGradientKernel kernel(0.7);
    const libewald::MultipoleKernel<2, 2, libewald::MultipoleKernelConvention::raw_derivative>
                                     gradient_kernel(0.7);
    libewald::TensorField<double, 3> positions(2);
    const auto set_position = [&](std::size_t particle, double x, double y, double z)
    {
        libewald::Tensor<double, 3> fractional;
        fractional(0)        = x;
        fractional(1)        = y;
        fractional(2)        = z;
        const auto cartesian = cell.fractional_to_cartesian(fractional);
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            positions(particle, axis) = cartesian(axis);
        }
    };
    set_position(0, 0.213, 0.347, 0.581);
    set_position(1, 0.694, 0.782, 0.126);
    libewald::TensorField<double, 3, 3> quadrupoles(2);
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            quadrupoles(0, row, column) =
                0.12 * static_cast<double>(row + 1) - 0.035 * static_cast<double>(column + 1);
            quadrupoles(1, row, column) =
                -0.08 * static_cast<double>(row + 1) + 0.025 * static_cast<double>(column);
        }
    }
    constexpr libewald::EwaldCutoffs cutoffs{
        .real_space       = 2.0,
        .reciprocal_space = 1.1,
    };
    libewald::MultipoleZeroModeContext zero_mode;
    zero_mode.volume = cell.volume();
    libewald::ParticleMeshPlan      plan(cell,
                                         kernel,
                                         libewald::ParticleMeshParameters{
                                             .grid                    = {.x = 7, .y = 7, .z = 7},
                                             .reciprocal_space_cutoff = cutoffs.reciprocal_space,
                                         },
                                         libewald::FftwBackend{},
                                         libewald::CubicBSplineMeshInterpolation{});
    libewald::ParticleMeshWorkspace workspace(plan);
    const libewald::AllPairsNeighborList neighbors(positions.size());

    const auto analytic = libewald::particle_mesh_periodic_virial(plan,
                                                                  gradient_kernel,
                                                                  cutoffs.real_space,
                                                                  positions,
                                                                  quadrupoles,
                                                                  zero_mode,
                                                                  workspace,
                                                                  neighbors,
                                                                  libewald::SerialExecutor{});
    const auto finite_difference = libewald::particle_mesh_periodic_virial_finite_difference(
        plan,
        cutoffs.real_space,
        positions,
        quadrupoles,
        [&](const libewald::PeriodicCell& strained_cell)
        {
            auto context   = zero_mode;
            context.volume = strained_cell.volume();
            return context;
        },
        workspace,
        neighbors,
        libewald::SerialExecutor{},
        libewald::MultipoleObservableContractions{});

    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            REQUIRE(analytic(row, column) ==
                    Catch::Approx(finite_difference(row, column)).margin(2.0e-7));
        }
    }
}
