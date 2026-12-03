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

    libewald::Tensor<double, 3> torque(const libewald::Tensor<double, 3>&,
                                       const libewald::Tensor<double, 3>&,
                                       double scale) const noexcept
    {
        libewald::Tensor<double, 3> result;
        result(2) = -scale;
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

TEST_CASE("dipole observables provide energy force and torque", "[observables]")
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

    const auto force  = libewald::dipole_force(dipole, gradient);
    const auto torque = libewald::dipole_torque(dipole, field);
    REQUIRE(libewald::dipole_energy(dipole, field) == Catch::Approx(-8.0));
    REQUIRE(force(0) == Catch::Approx(30.0));
    REQUIRE(force(1) == Catch::Approx(36.0));
    REQUIRE(force(2) == Catch::Approx(42.0));
    REQUIRE(torque(0) == Catch::Approx(7.0));
    REQUIRE(torque(1) == Catch::Approx(10.0));
    REQUIRE(torque(2) == Catch::Approx(-9.0));
}

TEST_CASE("generic multipole torque rotates every tensor axis", "[observables]")
{
    libewald::Tensor<double, 3, 3> moment;
    moment(0, 1) = 2.0;
    libewald::Tensor<double, 3, 3> field;
    field(1, 1) = 3.0;

    const auto torque = libewald::multipole_torque(moment, field);
    REQUIRE(torque(0) == Catch::Approx(0.0));
    REQUIRE(torque(1) == Catch::Approx(0.0));
    REQUIRE(torque(2) == Catch::Approx(6.0));
}

TEST_CASE("observable helpers dispatch to kernel contractions", "[observables][kernel]")
{
    CustomObservableKernel         kernel;
    libewald::Tensor<double, 3>    moment;
    libewald::Tensor<double, 3>    field;
    libewald::Tensor<double, 3, 3> gradient;

    REQUIRE(libewald::kernel_energy(kernel, moment, field, 3.0) == Catch::Approx(6.0));
    const auto force  = libewald::kernel_force(kernel, moment, gradient, 3.0);
    const auto torque = libewald::kernel_torque(kernel, moment, field, 3.0);
    REQUIRE(force(0) == Catch::Approx(3.0));
    REQUIRE(torque(2) == Catch::Approx(-3.0));
}
