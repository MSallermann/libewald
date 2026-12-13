#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>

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
    const auto expected = contract(cartesian.real_space(r), full);
    REQUIRE(symmetric.contract(symmetric.real_space(r), packed)() ==
            Catch::Approx(expected()).margin(1e-12));
    REQUIRE(tesseral.contract(tesseral.real_space(r), source)() ==
            Catch::Approx(expected()).margin(1e-12));
    const auto       derivative = tesseral.template spatial_derivative<1>();
    const auto       gradient   = derivative.contract(derivative.real_space(r), source);
    constexpr double h          = 1e-5;
    for (std::size_t a = 0; a < 3; ++a)
    {
        auto plus = r, minus = r;
        plus(a) += h;
        minus(a) -= h;
        const double fd = (tesseral.contract(tesseral.real_space(plus), source)() -
                           tesseral.contract(tesseral.real_space(minus), source)()) /
                          (2 * h);
        REQUIRE(gradient(a) == Catch::Approx(fd).epsilon(2e-7).margin(2e-8));
    }
    const SpatialDerivativeBundle<SymmetricMultipoleKernel<Rank>, 2> bundle(symmetric);
    static_assert(decltype(bundle)::result_type::size == 10);
    const auto values = bundle.contract(bundle.real_space(r), packed);
    REQUIRE(values(0) == Catch::Approx(expected()).margin(1e-12));
    const auto symmetric_gradient = symmetric.template spatial_derivative<1>();
    const auto grad = symmetric_gradient.contract(symmetric_gradient.real_space(r), packed);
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
    REQUIRE(charge.real_space(r)() == Catch::Approx(coulomb.real_space(r)()));
    REQUIRE(charge.reciprocal_space(r)() == Catch::Approx(coulomb.reciprocal_space(r)()));
    REQUIRE(charge.self()() == Catch::Approx(coulomb.self()()));
    const CartesianMultipoleKernel<1> dipole(1e-8);
    Tensor<double, 3>                 mu;
    mu(0)           = .4;
    mu(1)           = .7;
    const double r2 = 4.09;
    REQUIRE(contract(dipole.real_space(r), mu)() == Catch::Approx((.8 + .21) / std::pow(r2, 1.5)));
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
    const auto       gradient = kernel.spatial_derivative<1>().zero_mode(context);
    constexpr double h        = 1e-6;
    for (std::size_t a = 0; a < 3; ++a)
    {
        auto plus = r, minus = r;
        plus(a) += h;
        minus(a) -= h;
        REQUIRE(gradient(a) == Catch::Approx((kernel.zero_mode(context, plus)() -
                                              kernel.zero_mode(context, minus)()) /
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
            REQUIRE(kernel.zero_mode_strain(context, r, a, b)() ==
                    Catch::Approx((kernel.zero_mode(cp, plus)() - kernel.zero_mode(cm, minus)()) /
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
            check_scaled(kernel.real_space(r), physical.real_space(r), scale);
            check_scaled(kernel.reciprocal_space(r), physical.reciprocal_space(r), scale);
            check_scaled(kernel.self(), physical.self(), scale);
            check_scaled(kernel.zero_mode(context, r), physical.zero_mode(context, r), scale);
            const auto derivative           = kernel.template spatial_derivative<1>();
            const auto reference_derivative = physical.template spatial_derivative<1>();
            REQUIRE(derivative.options().result_convention == result_convention);
            REQUIRE(derivative.options().source_convention == source_convention);
            check_scaled(derivative.real_space(r), reference_derivative.real_space(r), scale);
            check_scaled(
                derivative.reciprocal_space(r), reference_derivative.reciprocal_space(r), scale);
            check_scaled(derivative.self(), reference_derivative.self(), scale);
            const SpatialDerivativeBundle<Kernel, 2> bundle(kernel), reference(physical);
            check_scaled(bundle.contract(bundle.real_space(r), source),
                         reference.contract(reference.real_space(r), source),
                         scale);
            check_scaled(bundle.zero_mode(context, r), reference.zero_mode(context, r), scale);
            for (std::size_t a = 0; a < 3; ++a)
                for (std::size_t b = 0; b < 3; ++b)
                {
                    check_scaled(kernel.real_space_strain(r, a, b),
                                 physical.real_space_strain(r, a, b),
                                 scale);
                    check_scaled(kernel.reciprocal_space_strain(r, a, b),
                                 physical.reciprocal_space_strain(r, a, b),
                                 scale);
                    check_scaled(kernel.zero_mode_strain(context, r, a, b),
                                 physical.zero_mode_strain(context, r, a, b),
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
