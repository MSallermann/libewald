#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/backends/fftw.hpp>
#include <libewald/kernels/coulomb_field.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/dipole_field.hpp>
#include <libewald/lattice_vectors.hpp>
#include <libewald/particle_mesh_ewald_sum.hpp>
#include <libewald/particle_mesh_field.hpp>
#include <libewald/particle_mesh_sum.hpp>
#include <libewald/periodic_virial.hpp>
#include <libewald/reciprocal_space_sum.hpp>
#include <numbers>
#include <stdexcept>
#include <tuple>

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

/** A real-space-only wrapper models an application-provided damped gradient. */
class ForwardingDipoleGradientKernel
{
    using base_type = libewald::DipoleFieldGradientKernel;

   public:
    using coordinate_type          = base_type::coordinate_type;
    using source_type              = base_type::source_type;
    using result_type              = base_type::result_type;
    using real_space_operator_type = base_type::real_space_operator_type;

    explicit ForwardingDipoleGradientKernel(double alpha) noexcept : base_(alpha) {}

    [[nodiscard]] real_space_operator_type real_space(
        const coordinate_type& displacement) const noexcept
    {
        auto result = base_.real_space(displacement);
        for (std::size_t component = 0; component < result.size; ++component)
        {
            result.data()[component] *= 1.1;
        }
        return result;
    }

   private:
    base_type base_;
};

}  // namespace

static_assert(libewald::MeshInterpolation<UnitWindowTrilinearInterpolation>);

TEST_CASE("Particle mesh applies the trilinear reciprocal correction", "[particle_mesh]")
{
    const auto                             cell = mesh_test_cell();
    const libewald::CoulombPotentialKernel kernel(0.7);
    const auto                             positions = grid_aligned_positions();
    libewald::TensorField<double>          charges(3);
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
    const libewald::PeriodicCell           updated_cell(updated_lattice);
    const libewald::CoulombPotentialKernel kernel(0.7);
    libewald::TensorField<double, 3>       positions(3);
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
    const auto                                 cell = mesh_test_cell();
    const libewald::CoulombFieldGradientKernel kernel(0.8);
    const auto                                 positions = grid_aligned_positions();
    libewald::TensorField<double>              charges(3);
    charges(0) = 1.0;
    charges(1) = -0.5;
    charges(2) = 0.75;

    constexpr double                 cutoff = 1.01;
    const libewald::ParticleMeshPlan plan(cell,
                                          kernel,
                                          libewald::ParticleMeshParameters{
                                              .grid                    = {.x = 5, .y = 5, .z = 5},
                                              .reciprocal_space_cutoff = cutoff,
                                          },
                                          libewald::FftwBackend{},
                                          UnitWindowTrilinearInterpolation{});

    const auto mesh   = libewald::particle_mesh_reciprocal_sum(plan, positions, charges);
    const auto direct = libewald::reciprocal_space_sum(cell, kernel, positions, charges, cutoff);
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
    const auto                             cell = mesh_test_cell();
    const libewald::CoulombPotentialKernel kernel(0.7);
    const auto                             positions = grid_aligned_positions();
    libewald::TensorField<double>          charges(3);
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
    const auto                             cell = mesh_test_cell();
    const libewald::CoulombPotentialKernel kernel(0.7);

    REQUIRE_THROWS_AS(libewald::ParticleMeshPlan(cell,
                                                 kernel,
                                                 libewald::ParticleMeshParameters{
                                                     .grid = {.x = 3, .y = 3, .z = 3},
                                                     .reciprocal_space_cutoff = 2.01,
                                                 },
                                                 libewald::FftwBackend{}),
                      std::invalid_argument);
}

TEST_CASE("Particle-mesh grid helper returns Nyquist-safe extents", "[particle_mesh]")
{
    libewald::PeriodicCell::matrix_type lattice;
    lattice(0, 0) = 2.0 * std::numbers::pi;
    lattice(1, 1) = 4.0 * std::numbers::pi;
    lattice(2, 2) = 6.0 * std::numbers::pi;
    const libewald::PeriodicCell cell(lattice);

    const auto grid = libewald::minimum_particle_mesh_grid(cell, 1.01);
    REQUIRE(grid == (libewald::GridShape{.x = 3, .y = 5, .z = 7}));

    const auto zero_mode_only = libewald::minimum_particle_mesh_grid(cell, 0.01);
    REQUIRE(zero_mode_only == (libewald::GridShape{.x = 2, .y = 2, .z = 2}));
    REQUIRE_THROWS_AS(libewald::minimum_particle_mesh_grid(cell, 0.0), std::invalid_argument);
}

TEST_CASE("Particle mesh shares one forward transform across field channels", "[particle_mesh]")
{
    const auto cell      = mesh_test_cell();
    using FieldKernel    = libewald::CoulombFieldKernel<0>;
    using GradientKernel = libewald::CoulombFieldKernel<1>;
    const FieldKernel             field_kernel(0.7);
    const GradientKernel          gradient_kernel(0.7);
    const auto                    positions = grid_aligned_positions();
    libewald::TensorField<double> charges(3);
    charges(0)                                    = 1.0;
    charges(1)                                    = -0.25;
    charges(2)                                    = 0.75;
    constexpr double                       cutoff = 1.01;
    const libewald::ParticleMeshParameters parameters{
        .grid                    = {.x = 5, .y = 5, .z = 5},
        .reciprocal_space_cutoff = cutoff,
    };
    libewald::ParticleMeshFieldPlan      plan(cell,
                                              parameters,
                                              libewald::FftwBackend{},
                                              libewald::TrilinearMeshInterpolation{},
                                              field_kernel,
                                              gradient_kernel);
    libewald::ParticleMeshFieldWorkspace workspace(plan);
    libewald::TensorField<double, 3>     field(positions.size());
    libewald::TensorField<double, 3, 3>  gradient(positions.size());
    libewald::ParticleMeshFieldViews<libewald::FftwBackend,
                                     libewald::TrilinearMeshInterpolation,
                                     FieldKernel,
                                     GradientKernel>
        results{field.view(), gradient.view()};
    libewald::particle_mesh_reciprocal_field_sum_into(
        plan, positions, charges, results, workspace, libewald::SerialExecutor{});

    const libewald::ParticleMeshPlan field_plan(
        cell, field_kernel, parameters, libewald::FftwBackend{});
    const libewald::ParticleMeshPlan gradient_plan(
        cell, gradient_kernel, parameters, libewald::FftwBackend{});
    const auto reference_field =
        libewald::particle_mesh_reciprocal_sum(field_plan, positions, charges);
    const auto reference_gradient =
        libewald::particle_mesh_reciprocal_sum(gradient_plan, positions, charges);
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            REQUIRE(field(particle, axis) ==
                    Catch::Approx(reference_field(particle, axis)).margin(1.0e-12));
            for (std::size_t derivative = 0; derivative < 3; ++derivative)
            {
                REQUIRE(
                    gradient(particle, axis, derivative) ==
                    Catch::Approx(reference_gradient(particle, axis, derivative)).margin(1.0e-12));
            }
        }
    }
}

TEST_CASE("Particle mesh field channels share reciprocal work in a complete sum", "[particle_mesh]")
{
    const auto cell      = mesh_test_cell();
    using FieldKernel    = libewald::CoulombFieldKernel<0>;
    using GradientKernel = libewald::CoulombFieldKernel<1>;
    const FieldKernel             field_kernel(0.7);
    const GradientKernel          gradient_kernel(0.7);
    const auto                    positions = grid_aligned_positions();
    libewald::TensorField<double> charges(3);
    charges(0)                                               = 1.0;
    charges(1)                                               = -0.25;
    charges(2)                                               = 0.75;
    constexpr double                       real_cutoff       = 3.0;
    constexpr double                       reciprocal_cutoff = 1.01;
    const libewald::ParticleMeshParameters parameters{
        .grid                    = {.x = 5, .y = 5, .z = 5},
        .reciprocal_space_cutoff = reciprocal_cutoff,
    };
    libewald::ParticleMeshFieldPlan      plan(cell,
                                              parameters,
                                              libewald::FftwBackend{},
                                              libewald::TrilinearMeshInterpolation{},
                                              field_kernel,
                                              gradient_kernel);
    libewald::ParticleMeshFieldWorkspace workspace(plan);
    libewald::TensorField<double, 3>     field(positions.size());
    libewald::TensorField<double, 3, 3>  gradient(positions.size());
    libewald::ParticleMeshFieldViews<libewald::FftwBackend,
                                     libewald::TrilinearMeshInterpolation,
                                     FieldKernel,
                                     GradientKernel>
                                              results{field.view(), gradient.view()};
    const FieldKernel::zero_mode_context_type context{};
    const auto                                contexts = std::tuple{context, context};
    const libewald::AllPairsNeighborList      neighbors(positions.size());
    libewald::particle_mesh_field_sum_into(plan,
                                           real_cutoff,
                                           positions,
                                           charges,
                                           results,
                                           contexts,
                                           workspace,
                                           neighbors,
                                           libewald::SerialExecutor{});

    const auto reference_field =
        libewald::particle_mesh_ewald_sum(cell,
                                          field_kernel,
                                          positions,
                                          charges,
                                          libewald::EwaldCutoffs{real_cutoff, reciprocal_cutoff},
                                          libewald::GridShape{.x = 5, .y = 5, .z = 5},
                                          context,
                                          libewald::FftwBackend{},
                                          libewald::TrilinearMeshInterpolation{});
    const auto reference_gradient =
        libewald::particle_mesh_ewald_sum(cell,
                                          gradient_kernel,
                                          positions,
                                          charges,
                                          libewald::EwaldCutoffs{real_cutoff, reciprocal_cutoff},
                                          libewald::GridShape{.x = 5, .y = 5, .z = 5},
                                          context,
                                          libewald::FftwBackend{},
                                          libewald::TrilinearMeshInterpolation{});
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            REQUIRE(field(particle, axis) ==
                    Catch::Approx(reference_field(particle, axis)).margin(1.0e-12));
            for (std::size_t derivative = 0; derivative < 3; ++derivative)
            {
                REQUIRE(
                    gradient(particle, axis, derivative) ==
                    Catch::Approx(reference_gradient(particle, axis, derivative)).margin(1.0e-12));
            }
        }
    }
}

TEST_CASE("Particle mesh fields and multipole virial share the forward transform",
          "[particle_mesh][periodic_virial]")
{
    const auto cell      = mesh_test_cell();
    using EnergyKernel   = libewald::DipoleFieldKernel;
    using GradientKernel = libewald::DipoleFieldGradientKernel;
    const EnergyKernel               energy_kernel(0.7);
    const GradientKernel             gradient_kernel(0.7);
    const auto                       positions = grid_aligned_positions();
    libewald::TensorField<double, 3> dipoles(positions.size());
    dipoles(0, 0)                                            = 1.0;
    dipoles(0, 1)                                            = -0.2;
    dipoles(1, 0)                                            = -0.4;
    dipoles(1, 2)                                            = 0.3;
    dipoles(2, 1)                                            = 0.7;
    constexpr double                       real_cutoff       = 3.0;
    constexpr double                       reciprocal_cutoff = 1.01;
    const libewald::ParticleMeshParameters parameters{
        .grid                    = {.x = 5, .y = 5, .z = 5},
        .reciprocal_space_cutoff = reciprocal_cutoff,
    };
    libewald::MultipoleZeroModeContext context;
    context.volume = cell.volume();
    for (std::size_t particle = 0; particle < dipoles.size(); ++particle)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            context.total_dipole(axis) += dipoles(particle, axis);
        }
    }

    libewald::ParticleMeshFieldPlan      plan(cell,
                                              parameters,
                                              libewald::FftwBackend{},
                                              libewald::TrilinearMeshInterpolation{},
                                              energy_kernel,
                                              gradient_kernel);
    libewald::ParticleMeshFieldWorkspace workspace(plan);
    libewald::TensorField<double, 3>     field(positions.size());
    libewald::TensorField<double, 3, 3>  gradient(positions.size());
    libewald::ParticleMeshFieldViews<libewald::FftwBackend,
                                     libewald::TrilinearMeshInterpolation,
                                     EnergyKernel,
                                     GradientKernel>
                                         results{field.view(), gradient.view()};
    const auto                           contexts = std::tuple{context, context};
    const libewald::AllPairsNeighborList neighbors(positions.size());
    const auto translations = libewald::real_space_lattice_translations(cell, real_cutoff);
    const ForwardingDipoleGradientKernel custom_gradient_kernel(0.7);
    const auto                           combined_virial =
        libewald::particle_mesh_field_sum_with_virial_into_with_translations(
            plan,
            custom_gradient_kernel,
            real_cutoff,
            translations,
            positions,
            dipoles,
            results,
            contexts,
            workspace,
            neighbors,
            libewald::SerialExecutor{});

    const libewald::ParticleMeshPlan separate_plan(cell,
                                                   energy_kernel,
                                                   parameters,
                                                   libewald::FftwBackend{},
                                                   libewald::TrilinearMeshInterpolation{});
    libewald::ParticleMeshWorkspace  separate_workspace(separate_plan);
    const auto                       separate_virial =
        libewald::particle_mesh_periodic_virial(separate_plan,
                                                custom_gradient_kernel,
                                                real_cutoff,
                                                positions,
                                                dipoles,
                                                context,
                                                separate_workspace,
                                                neighbors,
                                                libewald::SerialExecutor{});
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            REQUIRE(combined_virial(row, column) ==
                    Catch::Approx(separate_virial(row, column)).margin(1.0e-12));
        }
    }

    const auto separate_field =
        libewald::particle_mesh_ewald_sum(cell,
                                          energy_kernel,
                                          positions,
                                          dipoles,
                                          libewald::EwaldCutoffs{real_cutoff, reciprocal_cutoff},
                                          parameters.grid,
                                          context,
                                          libewald::FftwBackend{},
                                          libewald::TrilinearMeshInterpolation{});
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            REQUIRE(field(particle, axis) ==
                    Catch::Approx(separate_field(particle, axis)).margin(1.0e-12));
        }
    }
}

TEST_CASE("Particle mesh scalar field and virial share the forward transform",
          "[particle_mesh][periodic_virial]")
{
    const auto cell       = mesh_test_cell();
    using PotentialKernel = libewald::CoulombPotentialKernel;
    using FieldKernel     = libewald::CoulombFieldKernel<0>;
    const PotentialKernel         potential_kernel(0.7);
    const FieldKernel             field_kernel(0.7);
    const auto                    positions = grid_aligned_positions();
    libewald::TensorField<double> charges(positions.size());
    charges(0)                                               = 1.0;
    charges(1)                                               = -0.25;
    charges(2)                                               = -0.75;
    constexpr double                       real_cutoff       = 3.0;
    constexpr double                       reciprocal_cutoff = 1.01;
    const libewald::ParticleMeshParameters parameters{
        .grid                    = {.x = 5, .y = 5, .z = 5},
        .reciprocal_space_cutoff = reciprocal_cutoff,
    };
    libewald::MultipoleZeroModeContext field_context;
    field_context.volume = cell.volume();

    libewald::ParticleMeshFieldPlan      plan(cell,
                                              parameters,
                                              libewald::FftwBackend{},
                                              libewald::TrilinearMeshInterpolation{},
                                              potential_kernel,
                                              field_kernel);
    libewald::ParticleMeshFieldWorkspace workspace(plan);
    libewald::TensorField<double>        potential(positions.size());
    libewald::TensorField<double, 3>     field(positions.size());
    libewald::ParticleMeshFieldViews<libewald::FftwBackend,
                                     libewald::TrilinearMeshInterpolation,
                                     PotentialKernel,
                                     FieldKernel>
               results{potential.view(), field.view()};
    const auto contexts = std::tuple{PotentialKernel::zero_mode_context_type{}, field_context};
    const libewald::AllPairsNeighborList neighbors(positions.size());
    const auto translations = libewald::real_space_lattice_translations(cell, real_cutoff);
    const auto combined_virial =
        libewald::particle_mesh_field_sum_with_virial_into_with_translations(
            plan,
            real_cutoff,
            translations,
            positions,
            charges,
            results,
            contexts,
            workspace,
            neighbors,
            libewald::SerialExecutor{});

    const libewald::ParticleMeshPlan separate_plan(cell,
                                                   potential_kernel,
                                                   parameters,
                                                   libewald::FftwBackend{},
                                                   libewald::TrilinearMeshInterpolation{});
    libewald::ParticleMeshWorkspace  separate_workspace(separate_plan);
    const auto                       separate_virial =
        libewald::particle_mesh_periodic_virial(separate_plan,
                                                real_cutoff,
                                                positions,
                                                charges,
                                                PotentialKernel::zero_mode_context_type{},
                                                separate_workspace,
                                                neighbors,
                                                libewald::SerialExecutor{});
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            REQUIRE(combined_virial(row, column) ==
                    Catch::Approx(separate_virial(row, column)).margin(1.0e-12));
        }
    }
}
