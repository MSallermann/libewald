#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/observables.hpp>

namespace
{

struct CustomObservableKernel
{
    double energy(const libewald::Tensor<double, 3>&,
                  const libewald::Tensor<double, 3>&,
                  double scale) const noexcept
    {
        return 2.0 * scale;
    }

    libewald::Tensor<double, 3> force(const libewald::Tensor<double, 3>&,
                                      const libewald::Tensor<double, 3, 3>&,
                                      double scale) const noexcept
    {
        libewald::Tensor<double, 3> result;
        result(0) = scale;
        return result;
    }
};

}  // namespace

TEST_CASE("charge observables use the electric field convention", "[observables]")
{
    libewald::Tensor<double, 3> field;
    field(0) = 2.0;
    field(1) = -3.0;
    field(2) = 0.5;

    const auto force = libewald::charge_force(-4.0, field);
    REQUIRE(force(0) == Catch::Approx(-8.0));
    REQUIRE(force(1) == Catch::Approx(12.0));
    REQUIRE(force(2) == Catch::Approx(-2.0));
    REQUIRE(libewald::charge_energy(-4.0, 1.25) == Catch::Approx(-5.0));
}

TEST_CASE("dipole observables provide energy, force, and source gradient", "[observables]")
{
    libewald::Tensor<double, 3> dipole;
    dipole(0) = 1.0;
    dipole(1) = 2.0;
    dipole(2) = 3.0;

    libewald::Tensor<double, 3> field;
    field(0) = 4.0;
    field(1) = -1.0;
    field(2) = 2.0;

    libewald::Tensor<double, 3, 3> gradient;
    gradient(0, 0) = 1.0;
    gradient(0, 1) = 2.0;
    gradient(0, 2) = 3.0;
    gradient(1, 0) = 4.0;
    gradient(1, 1) = 5.0;
    gradient(1, 2) = 6.0;
    gradient(2, 0) = 7.0;
    gradient(2, 1) = 8.0;
    gradient(2, 2) = 9.0;

    const auto force = libewald::dipole_force(dipole, gradient);
    REQUIRE(libewald::dipole_energy(dipole, field) == Catch::Approx(-8.0));
    REQUIRE(force(0) == Catch::Approx(30.0));
    REQUIRE(force(1) == Catch::Approx(36.0));
    REQUIRE(force(2) == Catch::Approx(42.0));
}

TEST_CASE("observable helpers dispatch to kernel contractions", "[observables][kernel]")
{
    CustomObservableKernel         kernel;
    libewald::Tensor<double, 3>    moment;
    libewald::Tensor<double, 3>    field;
    libewald::Tensor<double, 3, 3> gradient;

    REQUIRE(libewald::kernel_energy(kernel, moment, field, 3.0) == Catch::Approx(6.0));
    const auto force = libewald::kernel_force(kernel, moment, gradient, 3.0);
    REQUIRE(force(0) == Catch::Approx(3.0));
}

TEST_CASE("observable evaluation writes caller-owned fields", "[observables]")
{
    const libewald::MultipoleKernel<1> kernel(0.8);

    libewald::TensorField<double, 3> dipoles(1);
    dipoles(0, 0) = 1.0;
    dipoles(0, 1) = 2.0;
    dipoles(0, 2) = 3.0;

    libewald::TensorField<double, 3> fields(1);
    fields(0, 0) = 4.0;
    fields(0, 1) = -1.0;
    fields(0, 2) = 2.0;

    libewald::TensorField<double, 3, 3> gradients(1);
    gradients(0, 0, 0) = 1.0;
    gradients(0, 0, 1) = 2.0;
    gradients(0, 0, 2) = 3.0;
    gradients(0, 1, 0) = 4.0;
    gradients(0, 1, 1) = 5.0;
    gradients(0, 1, 2) = 6.0;
    gradients(0, 2, 0) = 7.0;
    gradients(0, 2, 1) = 8.0;
    gradients(0, 2, 2) = 9.0;

    libewald::TensorField<double>                                      energies(1);
    libewald::TensorField<double, 3>                                   forces(1);
    libewald::TensorField<double, 3>                                   source_gradients(1);
    const libewald::ObservableOutputViews<libewald::Tensor<double, 3>> outputs{
        energies.view(), forces.view(), source_gradients.view()};

    libewald::evaluate_observables_into(
        kernel, dipoles, fields, gradients, outputs, libewald::SerialExecutor{});

    REQUIRE(energies(0) == Catch::Approx(-8.0));
    REQUIRE(forces(0, 0) == Catch::Approx(30.0));
    REQUIRE(forces(0, 1) == Catch::Approx(36.0));
    REQUIRE(forces(0, 2) == Catch::Approx(42.0));
    REQUIRE(source_gradients(0, 0) == Catch::Approx(-4.0));
    REQUIRE(source_gradients(0, 1) == Catch::Approx(1.0));
    REQUIRE(source_gradients(0, 2) == Catch::Approx(-2.0));
}
