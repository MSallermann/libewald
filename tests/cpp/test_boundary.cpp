#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/execution/host.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/yukawa.hpp>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace
{
libewald::PeriodicCell<> slab_cell()
{
    libewald::Tensor<double, 3, 3> lattice{};
    lattice(0, 0) = 10.0;
    lattice(1, 0) = 2.0;
    lattice(1, 1) = 10.0;
    lattice(0, 2) = 1.0;
    lattice(1, 2) = 3.0;
    lattice(2, 2) = 20.0;
    return libewald::PeriodicCell<>(lattice);
}
}  // namespace

TEST_CASE("Slab boundary geometry derives a triclinic plane normal", "[boundary]")
{
    const auto cell     = slab_cell();
    const auto geometry = libewald::detail::prepare_boundary_geometry(
        cell, libewald::BoundaryParameters<>{.condition = libewald::BoundaryCondition::slab});

    REQUIRE(geometry.condition == libewald::BoundaryCondition::slab);
    REQUIRE(geometry.area == Catch::Approx(100.0));
    REQUIRE(geometry.volume == Catch::Approx(2000.0));
    REQUIRE(geometry.normal(0) == Catch::Approx(0.0));
    REQUIRE(geometry.normal(1) == Catch::Approx(0.0));
    REQUIRE(geometry.normal(2) == Catch::Approx(1.0));
}

TEST_CASE("Coulomb slab hook evaluates the normal dipole correction", "[boundary]")
{
    using namespace libewald;
    using Executor = SerialExecutor;
    using Field    = FieldKernel<double, Executor>;

    const auto     cell = slab_cell();
    EwaldCutoffs<> cutoffs{3.0, 4.0};
    cutoffs.boundary.condition = BoundaryCondition::slab;
    std::vector<Field> kernels{Field(CoulombPotentialKernel<>(0.7))};
    PreparedPlan       plan(cell, cutoffs, kernels, Executor{});
    auto               workspace = plan.make_workspace(Executor{});

    TensorField<double, 3> positions(1);
    TensorField<double>    sources(1);
    TensorField<double>    output(1);
    positions[0](0) = 1.0;
    positions[0](1) = 2.0;
    positions[0](2) = 4.0;
    sources[0]()    = 1.0;

    CoulombPotentialKernel<>::zero_mode_context_type context;
    context.total_dipole(0) = 1.0;
    context.total_dipole(1) = 2.0;
    context.total_dipole(2) = 3.0;
    const std::array outputs{FieldOutput<double>{output.view(), context}};
    plan.evaluate_into(positions.view(),
                       sources.view(),
                       outputs,
                       workspace,
                       AllPairsNeighborList(1),
                       Executor{},
                       EwaldStage::boundary);

    REQUIRE(output[0]() == Catch::Approx(4.0 * std::numbers::pi * 3.0 * 4.0 / 2000.0));
}

TEST_CASE("Slab plans reject kernels without a boundary hook", "[boundary]")
{
    using namespace libewald;
    EwaldCutoffs<> cutoffs{3.0, 4.0};
    cutoffs.boundary.condition = BoundaryCondition::slab;
    using Field                = FieldKernel<double, SerialExecutor>;
    std::vector<Field> kernels{Field(YukawaChargeKernel<>(0.7, 0.4))};
    REQUIRE_THROWS_AS(PreparedPlan(slab_cell(), cutoffs, kernels, SerialExecutor{}),
                      std::invalid_argument);
}

TEST_CASE("Multipole kernels use the same general slab hook", "[boundary]")
{
    using namespace libewald;
    using Executor = SerialExecutor;
    using Field    = FieldKernel<double, Executor>;

    EwaldCutoffs<> cutoffs{3.0, 4.0};
    cutoffs.boundary.condition = BoundaryCondition::slab;
    std::vector<Field> kernels{Field(CartesianMultipoleKernel<1, 0>(0.7))};
    PreparedPlan       plan(slab_cell(), cutoffs, kernels, Executor{});
    auto               workspace = plan.make_workspace(Executor{});

    TensorField<double, 3> positions(1);
    TensorField<double, 3> sources(1);
    TensorField<double>    output(1);
    positions[0](2) = 4.0;
    MultipoleZeroModeContext<> context;
    context.total_dipole(2) = 3.0;
    const std::array outputs{FieldOutput<double>{output.view(), context}};
    plan.evaluate_into(positions.view(),
                       sources.view(),
                       outputs,
                       workspace,
                       AllPairsNeighborList(1),
                       Executor{},
                       EwaldStage::boundary);

    REQUIRE(output[0]() == Catch::Approx(4.0 * std::numbers::pi * 3.0 * 4.0 / 2000.0));
}

TEST_CASE("Spatial derivative bundles forward and pack slab boundary terms", "[boundary]")
{
    using namespace libewald;
    using Executor = SerialExecutor;
    using Field    = FieldKernel<double, Executor>;
    using Base     = CartesianMultipoleKernel<0, 0>;
    using Bundle   = SpatialDerivativeBundle<Base, 1>;

    static_assert(detail::BoundarySummationKernel<Bundle>);

    EwaldCutoffs<> cutoffs{3.0, 4.0};
    cutoffs.boundary.condition = BoundaryCondition::slab;
    std::vector<Field> kernels{Field(Bundle(Base{0.7}))};
    PreparedPlan       plan(slab_cell(), cutoffs, kernels, Executor{});
    auto               workspace = plan.make_workspace(Executor{});

    TensorField<double, 3> positions(1);
    TensorField<double>    sources(1);
    TensorField<double, 4> output(1);
    positions[0](2) = 4.0;
    MultipoleZeroModeContext<> context;
    context.total_dipole(2) = 3.0;
    const std::array outputs{FieldOutput<double>{output.view(), context}};
    plan.evaluate_into(positions.view(),
                       sources.view(),
                       outputs,
                       workspace,
                       AllPairsNeighborList(1),
                       Executor{},
                       EwaldStage::boundary);

    const auto coefficient = 4.0 * std::numbers::pi / 2000.0;
    REQUIRE(output[0](0) == Catch::Approx(coefficient * 3.0 * 4.0));
    REQUIRE(output[0](1) == Catch::Approx(0.0));
    REQUIRE(output[0](2) == Catch::Approx(0.0));
    REQUIRE(output[0](3) == Catch::Approx(coefficient * 3.0));
}
