#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/ewald/strain.hpp>
#include <libewald/ewald/summation/zero_mode.hpp>
#include <libewald/execution/host.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <numbers>

TEST_CASE("Coulomb zero mode fixes the average potential to zero", "[zero_mode]")
{
    const libewald::CoulombPotentialKernel<>                         kernel(0.7);
    const libewald::CoulombPotentialKernel<>::zero_mode_context_type context;

    libewald::TensorField<double>    contribution(3);
    libewald::TensorField<double, 3> positions(contribution.size());
    libewald::zero_mode_into(
        kernel, context, positions.view(), contribution.view(), libewald::SerialExecutor{});
    REQUIRE(contribution.size() == 3);
    for (std::size_t particle = 0; particle < contribution.size(); ++particle)
    {
        REQUIRE(contribution(particle) == 0.0);
    }
}

TEST_CASE("Dipole zero mode is a uniform boundary-dependent field", "[zero_mode]")
{
    const libewald::CartesianMultipoleKernel<1, 1>                   kernel(0.8);
    libewald::CartesianMultipoleKernel<1, 1>::zero_mode_context_type context;
    context.total_dipole(0)       = 1.0;
    context.total_dipole(1)       = -2.0;
    context.total_dipole(2)       = 0.5;
    context.volume                = 7.0;
    context.external_permittivity = 1.0;

    libewald::TensorField<double, 3> contribution(2);
    libewald::TensorField<double, 3> positions(contribution.size());
    libewald::zero_mode_into(
        kernel, context, positions.view(), contribution.view(), libewald::SerialExecutor{});
    const double prefactor = 4.0 * std::numbers::pi / (3.0 * context.volume);
    for (std::size_t particle = 0; particle < contribution.size(); ++particle)
    {
        for (std::size_t component = 0; component < 3; ++component)
        {
            REQUIRE(contribution(particle, component) ==
                    Catch::Approx(prefactor * context.total_dipole(component)));
        }
    }
}

TEST_CASE("Zero mode can produce an empty result field", "[zero_mode]")
{
    const libewald::CoulombPotentialKernel<>                         kernel(0.7);
    const libewald::CoulombPotentialKernel<>::zero_mode_context_type context;

    libewald::TensorField<double>    contribution;
    libewald::TensorField<double, 3> positions(contribution.size());
    libewald::zero_mode_into(
        kernel, context, positions.view(), contribution.view(), libewald::SerialExecutor{});
    REQUIRE(contribution.empty());
}

TEST_CASE("Potential boundary contribution uses target positions and strided outputs",
          "[zero_mode][potential]")
{
    const libewald::CartesianMultipoleKernel<1> kernel(0.8);
    libewald::MultipoleZeroModeContext<>        context;
    context.total_dipole(0)       = 2.;
    context.volume                = 7.;
    context.external_permittivity = 1.;
    double                                     coordinates[]{1., 0., 0., -3., 0., 0.};
    double                                     storage[]{99., 123., 99., 123.};
    libewald::TensorFieldView<const double, 3> positions(coordinates, 2);
    libewald::TensorFieldView<double>          values(storage, 2, {2});
    libewald::zero_mode_into(kernel, context, positions, values, libewald::SerialExecutor{});
    const double prefactor = 8. * std::numbers::pi / 21.;
    REQUIRE(storage[0] == Catch::Approx(prefactor));
    REQUIRE(storage[2] == Catch::Approx(-3. * prefactor));
    REQUIRE(storage[1] == 123.);
    REQUIRE(storage[3] == 123.);
    // The same signature also accepts kernels with a uniform zero mode.
    const libewald::CoulombPotentialKernel<> coulomb(0.8);
    libewald::zero_mode_into(coulomb, {}, positions, values, libewald::SerialExecutor{});
    REQUIRE(storage[0] == 0.);
    REQUIRE(storage[2] == 0.);
}

namespace
{
struct CountingZeroMode : libewald::CoulombPotentialKernel<>
{
    bool         uniform;
    std::size_t* calls;
    CountingZeroMode(bool is_uniform, std::size_t& count)
        : CoulombPotentialKernel(0.7), uniform(is_uniform), calls(&count)
    {
    }
    bool zero_mode_is_uniform() const noexcept { return uniform; }
    void zero_mode(const zero_mode_context_type&,
                   const coordinate_type&       position,
                   libewald::TensorView<double> output) const noexcept
    {
        ++*calls;
        output() = uniform ? 2.0 : position(0);
    }
};
}  // namespace

TEST_CASE("Zero-mode uniformity is selected per kernel instance", "[zero_mode]")
{
    using namespace libewald;
    TensorField<double, 3> positions(3);
    TensorField<double>    values(3), sources(3);
    for (std::size_t i = 0; i < 3; ++i) positions(i, 0) = double(i + 3);
    Tensor<double, 3, 3> lattice;
    for (std::size_t a = 0; a < 3; ++a) lattice(a, a) = 10;
    const SerialExecutor executor;
    for (bool uniform : {false, true})
    {
        std::size_t            calls = 0;
        const CountingZeroMode kernel(uniform, calls);
        zero_mode_into(kernel, {}, positions.view(), values.view(), executor);
        REQUIRE(calls == (uniform ? 1 : 3));
        for (std::size_t i = 0; i < 3; ++i) REQUIRE(values(i) == (uniform ? 2.0 : positions(i, 0)));

        std::vector<FieldKernel<double, SerialExecutor>> kernels{kernel};
        PreparedPlan                                     plan(
            PeriodicCell<double>(lattice), EwaldCutoffs<double>{1, 1}, kernels, executor);
        auto                                           workspace = plan.make_workspace(executor);
        const CountingZeroMode::zero_mode_context_type context;
        const std::array outputs{FieldOutput<double>{values.view(), context}};
        calls = 0;
        for (auto mode : {WriteMode::overwrite, WriteMode::add})
            plan.evaluate_into(positions.view(),
                               sources.view(),
                               outputs,
                               workspace,
                               AllPairsNeighborList(3),
                               executor,
                               EwaldStage::zero_mode,
                               mode);
        REQUIRE(calls == (uniform ? 2 : 6));
        for (std::size_t i = 0; i < 3; ++i)
            REQUIRE(values(i) == 2 * (uniform ? 2.0 : positions(i, 0)));
    }
}

TEST_CASE("Zero-mode uniformity propagates through derivative wrappers", "[zero_mode]")
{
    using namespace libewald;
    const CartesianMultipoleKernel<1, 0> potential(0.7);
    const CartesianMultipoleKernel<1, 1> field(0.7);
    REQUIRE_FALSE(potential.zero_mode_is_uniform());
    REQUIRE(field.zero_mode_is_uniform());
    REQUIRE(CartesianMultipoleKernel<2, 0>(0.7).zero_mode_is_uniform());
    REQUIRE_FALSE(StrainDerivativeKernel{potential}.zero_mode_is_uniform());
    REQUIRE(StrainDerivativeKernel{field}.zero_mode_is_uniform());
    REQUIRE_FALSE(SpatialDerivativeBundle<CartesianMultipoleKernel<1, 0>, 2>{potential}
                      .zero_mode_is_uniform());
    REQUIRE(
        SpatialDerivativeBundle<CartesianMultipoleKernel<1, 1>, 2>{field}.zero_mode_is_uniform());
}
