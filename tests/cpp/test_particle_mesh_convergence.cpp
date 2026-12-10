#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/convergence/particle_mesh.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <numbers>

TEST_CASE("Particle-mesh convergence estimates use the dipole field", "[particle_mesh_convergence]")
{
    libewald::PeriodicCell<>::matrix_type lattice;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        lattice(axis, axis) = 2.0 * std::numbers::pi;
    }
    const libewald::PeriodicCell<>                 cell(lattice);
    const libewald::CartesianMultipoleKernel<1, 0> kernel(0.7);

    libewald::TensorField<double, 3> positions(2);
    positions(0, 0) = 0.19;
    positions(0, 1) = 0.27;
    positions(0, 2) = 0.31;
    positions(1, 0) = 1.83;
    positions(1, 1) = 2.14;
    positions(1, 2) = 2.71;
    libewald::TensorField<double, 3> dipoles(2);
    dipoles(0, 0) = 1.0;
    dipoles(0, 1) = -0.5;
    dipoles(0, 2) = 0.25;
    dipoles(1, 0) = -0.3;
    dipoles(1, 1) = 0.7;
    dipoles(1, 2) = 0.4;

    libewald::MultipoleZeroModeContext<> zero_mode;
    zero_mode.total_dipole(0)       = 0.7;
    zero_mode.total_dipole(1)       = 0.2;
    zero_mode.total_dipole(2)       = 0.65;
    zero_mode.volume                = cell.volume();
    zero_mode.external_permittivity = 1.0;
    constexpr libewald::EwaldCutoffs<> cutoffs{
        .real_space       = 2.0,
        .reciprocal_space = 1.01,
    };
    const std::array<libewald::ParticleMeshEwaldSettings<>, 3> settings{
        libewald::ParticleMeshEwaldSettings<>{cutoffs, {.x = 5, .y = 5, .z = 5}},
        libewald::ParticleMeshEwaldSettings<>{cutoffs, {.x = 7, .y = 7, .z = 7}},
        libewald::ParticleMeshEwaldSettings<>{cutoffs, {.x = 9, .y = 9, .z = 9}},
    };

    const auto estimate = libewald::estimate_particle_mesh_field_convergence(
        settings, cell, kernel, positions, dipoles, zero_mode, libewald::FftwBackend<>{});

    REQUIRE(estimate.coarse_to_medium >= 0.0);
    REQUIRE(estimate.medium_to_fine >= 0.0);
    REQUIRE(estimate.fine_error >= 0.0);
    REQUIRE(std::isfinite(estimate.fine_error));
}
