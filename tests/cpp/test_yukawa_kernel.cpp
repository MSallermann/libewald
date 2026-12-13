#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <libewald/core/lattice_vectors.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/kernels/yukawa.hpp>
#include <numbers>

#include "../common/kernel_value.hpp"
#include "evaluate_reference.hpp"

namespace
{
libewald::PeriodicCell<> cubic_cell(double side_length)
{
    libewald::PeriodicCell<>::matrix_type lattice;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        lattice(axis, axis) = side_length;
    }
    return libewald::PeriodicCell<>(lattice);
}

libewald::TensorField<double> direct_periodic_yukawa_sum(
    const libewald::PeriodicCell<>&         cell,
    double                                  kappa,
    const libewald::TensorField<double, 3>& positions,
    const libewald::TensorField<double>&    charges,
    double                                  cutoff)
{
    libewald::TensorField<double> result(positions.size());
    for (std::size_t target = 0; target < positions.size(); ++target)
    {
        for (std::size_t source = 0; source < positions.size(); ++source)
        {
            libewald::PeriodicCell<>::vector_type displacement;
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                displacement(axis) = positions(target, axis) - positions(source, axis);
            }

            for (const auto& image : libewald::real_space_vectors(cell, displacement, cutoff))
            {
                const double radius = std::hypot(image(0), image(1), image(2));
                if (target == source && radius == 0.0)
                {
                    continue;
                }
                result(target) += charges(source) * std::exp(-kappa * radius) / radius;
            }
        }
    }
    return result;
}

}  // namespace

TEST_CASE("Yukawa charge kernel evaluates every Ewald contribution", "[kernel][yukawa]")
{
    constexpr double                     alpha = 0.8;
    constexpr double                     kappa = 1.3;
    const libewald::YukawaChargeKernel<> kernel(alpha, kappa);

    libewald::YukawaChargeKernel<>::coordinate_type displacement;
    displacement(0)            = 1.7;
    const double radius        = 1.7;
    const double shift         = kappa / (2.0 * alpha);
    const double expected_real = (std::exp(kappa * radius) * std::erfc(alpha * radius + shift) +
                                  std::exp(-kappa * radius) * std::erfc(alpha * radius - shift)) /
                                 (2.0 * radius);
    REQUIRE(kernel_test::real_space(kernel, displacement)() == Catch::Approx(expected_real));

    libewald::YukawaChargeKernel<>::coordinate_type wavevector;
    wavevector(0)                   = 1.0;
    wavevector(1)                   = 2.0;
    const double wavevector_squared = 5.0;
    const double denominator        = wavevector_squared + kappa * kappa;
    const double expected_reciprocal =
        4.0 * std::numbers::pi * std::exp(-denominator / (4.0 * alpha * alpha)) / denominator;
    REQUIRE(kernel_test::reciprocal_space(kernel, wavevector)() ==
            Catch::Approx(expected_reciprocal));

    const double expected_self = 2.0 * alpha * std::numbers::inv_sqrtpi * std::exp(-shift * shift) -
                                 kappa * std::erfc(shift);
    REQUIRE(kernel_test::self(kernel)() == Catch::Approx(expected_self));

    libewald::YukawaChargeKernel<>::zero_mode_context_type context;
    context.total_charge       = -1.2;
    context.volume             = 7.5;
    const double expected_zero = 4.0 * std::numbers::pi *
                                 std::exp(-kappa * kappa / (4.0 * alpha * alpha)) *
                                 context.total_charge / (kappa * kappa * context.volume);
    REQUIRE(kernel_test::zero_mode(kernel, context)() == Catch::Approx(expected_zero));
}

TEST_CASE("Complete Yukawa Ewald sum agrees with a direct periodic lattice sum",
          "[ewald_sum][yukawa]")
{
    constexpr double                     alpha = 0.9;
    constexpr double                     kappa = 1.1;
    const auto                           cell  = cubic_cell(3.5);
    const libewald::YukawaChargeKernel<> kernel(alpha, kappa);

    libewald::TensorField<double, 3> positions(3);
    positions(0, 0) = 0.1;
    positions(0, 1) = 0.2;
    positions(0, 2) = 0.3;
    positions(1, 0) = 1.0;
    positions(1, 1) = 0.4;
    positions(1, 2) = 1.3;
    positions(2, 0) = 2.4;
    positions(2, 1) = 2.0;
    positions(2, 2) = 0.7;

    libewald::TensorField<double> charges(3);
    charges(0) = 1.2;
    charges(1) = -0.4;
    charges(2) = 0.7;

    libewald::YukawaChargeKernel<>::zero_mode_context_type context;
    context.total_charge = charges(0) + charges(1) + charges(2);
    context.volume       = cell.volume();

    const auto ewald     = test_support::direct(cell,
                                                kernel,
                                                positions,
                                                charges,
                                                libewald::EwaldCutoffs<>{
                                                    .real_space       = 6.0,
                                                    .reciprocal_space = 7.5,
                                                },
                                                context);
    const auto direct_18 = direct_periodic_yukawa_sum(cell, kappa, positions, charges, 18.0);
    const auto direct_20 = direct_periodic_yukawa_sum(cell, kappa, positions, charges, 20.0);

    // The nonzero total charge makes the finite reciprocal zero mode sizeable,
    // so this comparison also fails if that term is accidentally omitted.
    REQUIRE(std::abs(kernel_test::zero_mode(kernel, context)()) > 0.1);
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        // The two direct cutoffs demonstrate that the reference itself has
        // converged before it is used to assess the Ewald result.
        REQUIRE(direct_18(particle) == Catch::Approx(direct_20(particle)).margin(5.0e-8));
        REQUIRE(ewald(particle) == Catch::Approx(direct_20(particle)).margin(5.0e-8));
    }
}
