#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/backends/fftw.hpp>
#include <libewald/kernels/coulomb.hpp>
#include <libewald/kernels/dipole_field.hpp>
#include <libewald/particle_mesh_sum.hpp>
#include <libewald/reciprocal_space_sum.hpp>
#include <numbers>
#include <stdexcept>

namespace
{
libewald::PeriodicCell mesh_test_cell()
{
    libewald::PeriodicCell::matrix_type lattice;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        lattice(axis, axis) = 2.0 * std::numbers::pi;
    }
    return libewald::PeriodicCell(lattice);
}

libewald::TensorField<double, 3> grid_aligned_positions()
{
    libewald::TensorField<double, 3> positions(3);
    positions(1, 0) = 2.0 * std::numbers::pi / 5.0;
    positions(1, 1) = 4.0 * std::numbers::pi / 5.0;
    positions(2, 0) = 6.0 * std::numbers::pi / 5.0;
    positions(2, 2) = 8.0 * std::numbers::pi / 5.0;
    return positions;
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

static_assert(libewald::MeshInterpolation<UnitWindowTrilinearInterpolation>);

TEST_CASE("Particle mesh applies the trilinear reciprocal correction", "[particle_mesh]")
{
    const auto                          cell = mesh_test_cell();
    const libewald::CoulombChargeKernel kernel(0.7);
    const auto                          positions = grid_aligned_positions();
    libewald::TensorField<double>       charges(3);
    charges(0) = 1.0;
    charges(1) = -0.25;
    charges(2) = 0.75;

    constexpr double                 cutoff = 1.01;
    const libewald::ParticleMeshPlan plan(cell,
                                          kernel,
                                          libewald::ParticleMeshParameters{
                                              .grid                    = {.x = 5, .y = 5, .z = 5},
                                              .reciprocal_space_cutoff = cutoff,
                                          },
                                          libewald::FftwBackend{});

    const auto   mesh   = libewald::particle_mesh_reciprocal_sum(plan, positions, charges);
    const auto   direct = libewald::reciprocal_space_sum(cell, kernel, positions, charges, cutoff);
    const double window = libewald::TrilinearMeshInterpolation{}.fourier_window(
        {.x = 1, .y = 0, .z = 0}, plan.parameters().grid);
    const double correction = 1.0 / (window * window);
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        REQUIRE(mesh(particle) == Catch::Approx(correction * direct(particle)).margin(1.0e-12));
    }
}

TEST_CASE("Particle mesh plan updates cell-dependent operators", "[particle_mesh]")
{
    const auto                          initial_cell = mesh_test_cell();
    libewald::PeriodicCell::matrix_type updated_lattice;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        updated_lattice(axis, axis) = 4.0 * std::numbers::pi;
    }
    const libewald::PeriodicCell        updated_cell(updated_lattice);
    const libewald::CoulombChargeKernel kernel(0.7);
    libewald::TensorField<double, 3>    positions(3);
    positions(1, 0) = 4.0 * std::numbers::pi / 5.0;
    positions(1, 1) = 8.0 * std::numbers::pi / 5.0;
    positions(2, 0) = 12.0 * std::numbers::pi / 5.0;
    positions(2, 2) = 16.0 * std::numbers::pi / 5.0;
    libewald::TensorField<double> charges(3);
    charges(0) = 1.0;
    charges(1) = -0.25;
    charges(2) = 0.75;

    constexpr double                cutoff = 1.01;
    libewald::ParticleMeshPlan      plan(initial_cell,
                                         kernel,
                                         libewald::ParticleMeshParameters{
                                             .grid                    = {.x = 5, .y = 5, .z = 5},
                                             .reciprocal_space_cutoff = cutoff,
                                         },
                                         libewald::FftwBackend{},
                                         UnitWindowTrilinearInterpolation{});
    libewald::ParticleMeshWorkspace workspace(plan);
    plan.update_cell(updated_cell);

    libewald::TensorField<double> mesh(positions.size());
    libewald::particle_mesh_reciprocal_sum_into(plan, positions, charges, mesh.view(), workspace);
    const auto direct =
        libewald::reciprocal_space_sum(updated_cell, kernel, positions, charges, cutoff);
    REQUIRE(plan.cell().volume() == Catch::Approx(updated_cell.volume()));
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        REQUIRE(mesh(particle) == Catch::Approx(direct(particle)).margin(1.0e-12));
    }
}

TEST_CASE("Particle mesh accepts an independently replaceable interpolation policy",
          "[particle_mesh]")
{
    const auto                                cell = mesh_test_cell();
    const libewald::DipoleFieldGradientKernel kernel(0.8);
    const auto                                positions = grid_aligned_positions();
    libewald::TensorField<double, 3>          dipoles(3);
    dipoles(0, 0) = 1.0;
    dipoles(0, 2) = -0.5;
    dipoles(1, 1) = 0.75;
    dipoles(2, 0) = -0.25;
    dipoles(2, 2) = 1.5;

    constexpr double                 cutoff = 1.01;
    const libewald::ParticleMeshPlan plan(cell,
                                          kernel,
                                          libewald::ParticleMeshParameters{
                                              .grid                    = {.x = 5, .y = 5, .z = 5},
                                              .reciprocal_space_cutoff = cutoff,
                                          },
                                          libewald::FftwBackend{},
                                          UnitWindowTrilinearInterpolation{});

    const auto mesh   = libewald::particle_mesh_reciprocal_sum(plan, positions, dipoles);
    const auto direct = libewald::reciprocal_space_sum(cell, kernel, positions, dipoles, cutoff);
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                REQUIRE(mesh(particle, row, column) ==
                        Catch::Approx(direct(particle, row, column)).margin(1.0e-12));
            }
        }
    }
}

TEST_CASE("Particle mesh accepts cubic B-spline interpolation", "[particle_mesh]")
{
    const auto                          cell = mesh_test_cell();
    const libewald::CoulombChargeKernel kernel(0.7);
    const auto                          positions = grid_aligned_positions();
    libewald::TensorField<double>       charges(3);
    charges(0) = 1.0;
    charges(1) = -0.25;
    charges(2) = 0.75;

    constexpr double                 cutoff = 1.01;
    const libewald::ParticleMeshPlan plan(cell,
                                          kernel,
                                          libewald::ParticleMeshParameters{
                                              .grid                    = {.x = 5, .y = 5, .z = 5},
                                              .reciprocal_space_cutoff = cutoff,
                                          },
                                          libewald::FftwBackend{},
                                          libewald::CubicBSplineMeshInterpolation{});

    const auto        shape  = plan.parameters().grid;
    const double      window = plan.interpolation().fourier_window({.x = 1, .y = 0, .z = 0}, shape);
    const std::size_t mode   = shape.y * shape.z;
    REQUIRE(plan.reciprocal_correction(mode) == Catch::Approx(1.0 / (window * window)));

    const auto result = libewald::particle_mesh_reciprocal_sum(plan, positions, charges);
    for (std::size_t particle = 0; particle < result.size(); ++particle)
    {
        REQUIRE(std::isfinite(result(particle)));
    }
}

TEST_CASE("Particle-mesh plans reject a grid that aliases retained modes", "[particle_mesh]")
{
    const auto                          cell = mesh_test_cell();
    const libewald::CoulombChargeKernel kernel(0.7);

    REQUIRE_THROWS_AS(libewald::ParticleMeshPlan(cell,
                                                 kernel,
                                                 libewald::ParticleMeshParameters{
                                                     .grid = {.x = 3, .y = 3, .z = 3},
                                                     .reciprocal_space_cutoff = 2.01,
                                                 },
                                                 libewald::FftwBackend{}),
                      std::invalid_argument);
}
