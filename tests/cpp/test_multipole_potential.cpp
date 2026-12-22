#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>

#include "../common/kernel_value.hpp"

namespace
{
template <std::size_t Rank>
void check_potential()
{
    using namespace libewald;
    const CartesianMultipoleKernel<Rank> cartesian(.7);
    const SymmetricMultipoleKernel<Rank> symmetric(.7);
    const TesseralMultipoleKernel<Rank>  tesseral(.7);
    static_assert(decltype(cartesian)::result_type::rank == 0);
    static_assert(decltype(symmetric)::result_type::rank == 0);
    static_assert(decltype(tesseral)::result_type::rank == 0);
    typename decltype(tesseral)::source_type source;
    for (std::size_t i = 0; i < source.size; ++i) source.data()[i] = .2 + .03 * i;
    const auto        full   = multipole::expand_tesseral<Rank>(source);
    const auto        packed = multipole::pack_symmetric<Rank>(full);
    Tensor<double, 3> r;
    r(0)                = .7;
    r(1)                = -.4;
    r(2)                = .6;
    const auto expected = contract(kernel_test::real_space(cartesian, r), full);
    REQUIRE(kernel_test::contract(symmetric, kernel_test::real_space(symmetric, r), packed)() ==
            Catch::Approx(expected()).margin(1e-12));
    REQUIRE(kernel_test::contract(tesseral, kernel_test::real_space(tesseral, r), source)() ==
            Catch::Approx(expected()).margin(1e-12));
    const auto derivative = tesseral.template spatial_derivative<1>();
    const auto gradient =
        kernel_test::contract(derivative, kernel_test::real_space(derivative, r), source);
    constexpr double h = 1e-5;
    for (std::size_t a = 0; a < 3; ++a)
    {
        auto plus = r, minus = r;
        plus(a) += h;
        minus(a) -= h;
        const double fd =
            (kernel_test::contract(tesseral, kernel_test::real_space(tesseral, plus), source)() -
             kernel_test::contract(tesseral, kernel_test::real_space(tesseral, minus), source)()) /
            (2 * h);
        REQUIRE(gradient(a) == Catch::Approx(fd).epsilon(2e-7).margin(2e-8));
    }
    const SpatialDerivativeBundle<SymmetricMultipoleKernel<Rank>, 2> bundle(symmetric);
    static_assert(decltype(bundle)::result_type::size == 10);
    const auto values = bundle.evaluate_real_space(r, packed);
    REQUIRE(values(0) == Catch::Approx(expected()).margin(1e-12));
    const auto symmetric_gradient = symmetric.template spatial_derivative<1>();
    const auto grad               = kernel_test::contract(
        symmetric_gradient, kernel_test::real_space(symmetric_gradient, r), packed);
    for (std::size_t a = 0; a < 3; ++a)
        REQUIRE(values(1 + a) == Catch::Approx(grad(a)).margin(1e-12));
}
}  // namespace

TEST_CASE("Multipole order zero is a scalar potential in every representation",
          "[multipole][potential]")
{
    check_potential<0>();
    check_potential<1>();
    check_potential<2>();
    check_potential<3>();
    check_potential<4>();
}

TEST_CASE("Charge potential agrees with Coulomb and dipole potential has the physical sign",
          "[multipole][potential]")
{
    using namespace libewald;
    const CartesianMultipoleKernel<0> charge(.8);
    const CoulombPotentialKernel<>    coulomb(.8);
    Tensor<double, 3>                 r;
    r(0) = 2.;
    r(1) = .3;
    REQUIRE(kernel_test::real_space(charge, r)() ==
            Catch::Approx(kernel_test::real_space(coulomb, r)()));
    REQUIRE(kernel_test::reciprocal_space(charge, r)() ==
            Catch::Approx(kernel_test::reciprocal_space(coulomb, r)()));
    REQUIRE(kernel_test::self(charge)() == Catch::Approx(kernel_test::self(coulomb)()));
    const CartesianMultipoleKernel<1> dipole(1e-8);
    Tensor<double, 3>                 mu;
    mu(0)           = .4;
    mu(1)           = .7;
    const double r2 = 4.09;
    REQUIRE(contract(kernel_test::real_space(dipole, r), mu)() ==
            Catch::Approx((.8 + .21) / std::pow(r2, 1.5)));
}

TEST_CASE("Potential boundary derivatives include target motion", "[multipole][potential][strain]")
{
    using namespace libewald;
    const SymmetricMultipoleKernel<0> kernel(.8);
    MultipoleZeroModeContext<>        context;
    context.volume                = 10;
    context.external_permittivity = 1;
    context.total_dipole(0)       = .4;
    context.total_dipole(1)       = .7;
    Tensor<double, 3> r;
    r(0)                      = .8;
    r(1)                      = -.5;
    r(2)                      = .2;
    const auto       gradient = kernel_test::zero_mode(kernel.spatial_derivative<1>(), context);
    constexpr double h        = 1e-6;
    for (std::size_t a = 0; a < 3; ++a)
    {
        auto plus = r, minus = r;
        plus(a) += h;
        minus(a) -= h;
        REQUIRE(gradient(a) == Catch::Approx((kernel_test::zero_mode(kernel, context, plus)() -
                                              kernel_test::zero_mode(kernel, context, minus)()) /
                                             (2 * h))
                                   .margin(1e-10));
        for (std::size_t b = 0; b < 3; ++b)
        {
            auto cp = context, cm = context;
            plus  = r;
            minus = r;
            plus(a) += h * r(b);
            minus(a) -= h * r(b);
            cp.total_dipole(a) += h * context.total_dipole(b);
            cm.total_dipole(a) -= h * context.total_dipole(b);
            if (a == b)
            {
                cp.volume *= 1 + h;
                cm.volume *= 1 - h;
            }
            REQUIRE(kernel_test::zero_mode_strain(kernel, context, r, a, b)() ==
                    Catch::Approx((kernel_test::zero_mode(kernel, cp, plus)() -
                                   kernel_test::zero_mode(kernel, cm, minus)()) /
                                  (2 * h))
                        .margin(1e-10));
        }
    }
}

namespace
{
template <class Value>
void check_scaled(const Value& actual, const Value& expected, double scale)
{
    if constexpr (requires {
                      actual.real;
                      actual.imaginary;
                  })
    {
        check_scaled(actual.real, expected.real, scale);
        check_scaled(actual.imaginary, expected.imaginary, scale);
    }
    else
        for (std::size_t c = 0; c < Value::size; ++c)
            REQUIRE(actual.data()[c] == Catch::Approx(scale * expected.data()[c]).margin(1e-12));
}

template <class Kernel>
void check_runtime_conventions()
{
    using namespace libewald;
    const Kernel                     physical(.7);
    typename Kernel::coordinate_type r;
    r(0) = .7;
    r(1) = -.4;
    r(2) = .6;
    typename Kernel::source_type source;
    for (std::size_t c = 0; c < source.size; ++c) source.data()[c] = .2 + .03 * c;
    typename Kernel::zero_mode_context_type context;
    context.volume                = 7.;
    context.external_permittivity = 1.;
    context.total_dipole(0)       = .4;
    context.total_dipole(1)       = -.2;
    for (const auto source_convention :
         {MultipoleKernelConvention::physical_potential, MultipoleKernelConvention::raw_derivative})
        for (const auto result_convention : {MultipoleResultConvention::potential_derivative,
                                             MultipoleResultConvention::electric_field})
        {
            const Kernel kernel(.7, {source_convention, result_convention});
            const double scale =
                (source_convention == MultipoleKernelConvention::raw_derivative &&
                         Kernel::multipole_order % 2
                     ? -1.
                     : 1.) *
                (result_convention == MultipoleResultConvention::electric_field ? -1. : 1.);
            check_scaled(
                kernel_test::real_space(kernel, r), kernel_test::real_space(physical, r), scale);
            check_scaled(kernel_test::reciprocal_space(kernel, r),
                         kernel_test::reciprocal_space(physical, r),
                         scale);
            check_scaled(kernel_test::self(kernel), kernel_test::self(physical), scale);
            check_scaled(kernel_test::zero_mode(kernel, context, r),
                         kernel_test::zero_mode(physical, context, r),
                         scale);
            const auto derivative           = kernel.template spatial_derivative<1>();
            const auto reference_derivative = physical.template spatial_derivative<1>();
            REQUIRE(derivative.options().result_convention == result_convention);
            REQUIRE(derivative.options().source_convention == source_convention);
            check_scaled(kernel_test::real_space(derivative, r),
                         kernel_test::real_space(reference_derivative, r),
                         scale);
            check_scaled(kernel_test::reciprocal_space(derivative, r),
                         kernel_test::reciprocal_space(reference_derivative, r),
                         scale);
            check_scaled(
                kernel_test::self(derivative), kernel_test::self(reference_derivative), scale);
            const SpatialDerivativeBundle<Kernel, 2> bundle(kernel), reference(physical);
            check_scaled(bundle.evaluate_real_space(r, source),
                         reference.evaluate_real_space(r, source),
                         scale);
            check_scaled(kernel_test::zero_mode(bundle, context, r),
                         kernel_test::zero_mode(reference, context, r),
                         scale);
            for (std::size_t a = 0; a < 3; ++a)
                for (std::size_t b = 0; b < 3; ++b)
                {
                    check_scaled(kernel_test::real_space_strain(kernel, r, a, b),
                                 kernel_test::real_space_strain(physical, r, a, b),
                                 scale);
                    check_scaled(kernel_test::reciprocal_space_strain(kernel, r, a, b),
                                 kernel_test::reciprocal_space_strain(physical, r, a, b),
                                 scale);
                    check_scaled(kernel_test::zero_mode_strain(kernel, context, r, a, b),
                                 kernel_test::zero_mode_strain(physical, context, r, a, b),
                                 scale);
                }
            if constexpr (requires { kernel.prepare_reciprocal_strain(r); })
            {
                const auto prepared = kernel.prepare_reciprocal_strain(r);
                const auto expected = physical.prepare_reciprocal_strain(r);
                check_scaled(prepared.value.field, expected.value.field, scale);
                for (std::size_t a = 0; a < 3; ++a)
                    check_scaled(prepared.field_gradient[a], expected.field_gradient[a], scale);
            }
        }
}
}  // namespace

TEST_CASE("Runtime multipole conventions propagate to every evaluation path",
          "[multipole][convention]")
{
    using namespace libewald;
    check_runtime_conventions<CartesianMultipoleKernel<0, 1>>();
    check_runtime_conventions<CartesianMultipoleKernel<1, 1>>();
    check_runtime_conventions<CartesianMultipoleKernel<2, 1>>();
    check_runtime_conventions<SymmetricMultipoleKernel<0, 1>>();
    check_runtime_conventions<SymmetricMultipoleKernel<1, 1>>();
    check_runtime_conventions<SymmetricMultipoleKernel<2, 1>>();
    check_runtime_conventions<TesseralMultipoleKernel<0, 1>>();
    check_runtime_conventions<TesseralMultipoleKernel<1, 1>>();
    check_runtime_conventions<TesseralMultipoleKernel<2, 1>>();
}

TEST_CASE("Complete delta pairings count equal-axis matches", "[multipole][self]")
{
    std::array<bool, 6> used{};
    const auto          count = [&](const std::array<std::size_t, 6>& indices)
    { return libewald::kernels::count_complete_delta_pairings<6, double>(indices, used); };
    REQUIRE(count({0, 0, 0, 0, 0, 0}) == 15);
    REQUIRE(count({0, 0, 1, 1, 1, 1}) == 3);
    REQUIRE(count({0, 0, 1, 1, 2, 2}) == 1);
    REQUIRE(count({0, 0, 0, 1, 1, 1}) == 0);
    used[0] = used[1] = true;
    REQUIRE(count({0, 0, 0, 0, 0, 0}) == 3);
    const auto saved = used;
    REQUIRE(count({0, 0, 1, 1, 2, 2}) == 1);
    REQUIRE(used == saved);
}
