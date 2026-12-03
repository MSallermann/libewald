#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald_sum.hpp>
#include <libewald/execution.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/neighbor_list.hpp>
#include <libewald/particle_mesh_ewald_sum.hpp>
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
