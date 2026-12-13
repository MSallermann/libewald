#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/multipole_conversion.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <numbers>
#include <type_traits>

#include "../common/kernel_value.hpp"

#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>

#include "evaluate_reference.hpp"
#endif

namespace
{
template <class Left, class Right>
void require_close(const Left& left, const Right& right, double tolerance = 1.0e-12)
{
    REQUIRE(left.size == right.size);
    for (std::size_t component = 0; component < left.size; ++component)
        REQUIRE(left.data()[component] == Catch::Approx(right.data()[component]).margin(tolerance));
}
}  // namespace

TEST_CASE("Packed multipole contractions accept prepared layouts", "[multipole][contraction]")
{
    using Symmetric = libewald::SymmetricMultipoleKernel<1, 1>;
    using Tesseral  = libewald::TesseralMultipoleKernel<1, 1>;

    libewald::Tensor<double, 3> displacement;
    displacement(0) = 0.7;
    displacement(1) = -0.3;
    displacement(2) = 0.4;

    Symmetric::source_type symmetric_source;
    symmetric_source(0) = 0.2;
    symmetric_source(1) = -0.5;
    symmetric_source(2) = 0.8;

    Tesseral::source_type tesseral_source;
    tesseral_source(0) = 0.2;
    tesseral_source(1) = -0.5;
    tesseral_source(2) = 0.8;

    const Symmetric symmetric_kernel(0.7);
    const Tesseral  tesseral_kernel(0.7);
    const auto      symmetric_operator = kernel_test::real_space(symmetric_kernel, displacement);
    const auto      tesseral_operator  = kernel_test::real_space(tesseral_kernel, displacement);

    const auto symmetric_layout =
        libewald::make_contraction_layout(symmetric_operator, symmetric_source);
    const auto tesseral_layout =
        libewald::make_contraction_layout(tesseral_operator, tesseral_source);
    const auto symmetric_reference =
        symmetric_kernel.contract(symmetric_operator, symmetric_source);
    const auto symmetric_prepared = libewald::detail::contract_with_kernel(
        symmetric_kernel, symmetric_operator, symmetric_source, symmetric_layout);
    const auto tesseral_reference = tesseral_kernel.contract(tesseral_operator, tesseral_source);
    const auto tesseral_prepared  = libewald::detail::contract_with_kernel(
        tesseral_kernel, tesseral_operator, tesseral_source, tesseral_layout);

    require_close(symmetric_prepared, symmetric_reference);
    require_close(tesseral_prepared, tesseral_reference);
}

#ifdef LIBEWALD_HAS_FFTW
TEST_CASE("Compressed multipole representations agree through PME", "[multipole][pme]")
{
    using Cartesian = libewald::CartesianMultipoleKernel<2, 1>;
    using Symmetric = libewald::SymmetricMultipoleKernel<2, 1>;
    using Tesseral  = libewald::TesseralMultipoleKernel<2, 1>;

    libewald::TensorField<double, 3> positions(2);
    positions(1, 0) = 2.0 * std::numbers::pi / 5.0;
    libewald::detail::field_for_tensor_t<typename Tesseral::source_type> tesseral_sources(2);
    tesseral_sources(0, 0) = 0.3;
    tesseral_sources(0, 1) = -0.5;
    tesseral_sources(0, 2) = 0.2;
    tesseral_sources(0, 3) = 0.7;
    tesseral_sources(0, 4) = -0.1;
    tesseral_sources(1, 0) = -0.4;
    tesseral_sources(1, 1) = 0.6;
    tesseral_sources(1, 2) = 0.1;
    tesseral_sources(1, 3) = -0.2;
    tesseral_sources(1, 4) = 0.8;

    libewald::detail::field_for_tensor_t<typename Cartesian::source_type> cartesian_sources(2);
    libewald::detail::field_for_tensor_t<typename Symmetric::source_type> symmetric_sources(2);
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        const auto full   = libewald::multipole::expand_tesseral<2>(tesseral_sources[particle]);
        const auto packed = libewald::multipole::pack_symmetric<2>(full);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) cartesian_sources(particle, i, j) = full(i, j);
        for (std::size_t component = 0; component < packed.size; ++component)
            symmetric_sources(particle, component) = packed.data()[component];
    }

    libewald::Tensor<double, 3, 3> lattice;
    for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = 2.0 * std::numbers::pi;
    const libewald::PeriodicCell<double>     cell(lattice);
    constexpr libewald::EwaldCutoffs<double> cutoffs{.real_space = 2.0, .reciprocal_space = 2.01};
    constexpr libewald::GridShape            grid{.x = 8, .y = 8, .z = 8};

    typename Cartesian::zero_mode_context_type cartesian_context;
    typename Symmetric::zero_mode_context_type symmetric_context;
    typename Tesseral::zero_mode_context_type  tesseral_context;
    const auto cartesian = test_support::mesh(cell,
                                              Cartesian(0.7),
                                              positions,
                                              cartesian_sources,
                                              cutoffs,
                                              grid,
                                              cartesian_context,
                                              libewald::FftwBackend<>{1});
    const auto symmetric = test_support::mesh(cell,
                                              Symmetric(0.7),
                                              positions,
                                              symmetric_sources,
                                              cutoffs,
                                              grid,
                                              symmetric_context,
                                              libewald::FftwBackend<>{1});
    const auto tesseral  = test_support::mesh(cell,
                                              Tesseral(0.7),
                                              positions,
                                              tesseral_sources,
                                              cutoffs,
                                              grid,
                                              tesseral_context,
                                              libewald::FftwBackend<>{1});
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
        for (std::size_t component = 0; component < 3; ++component)
        {
            REQUIRE(symmetric(particle, component) ==
                    Catch::Approx(cartesian(particle, component)).margin(1.0e-10));
            REQUIRE(tesseral(particle, component) ==
                    Catch::Approx(cartesian(particle, component)).margin(1.0e-10));
        }
}
#endif

#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/ewald/strain.hpp>

namespace
{
template <std::size_t Rank, class Packed, class Full>
void require_symmetric_close(const Packed& packed, const Full& full)
{
    static_assert(Packed::size == libewald::SymmetricCartesianLayout<Rank>::component_count);
    for (std::size_t i = 0; i < Full::size; ++i)
        REQUIRE(packed.data()[libewald::SymmetricCartesianLayout<Rank>::from_cartesian(i)] ==
                Catch::Approx(full.data()[i]).margin(2e-10));
}

template <class Base, class Source, class FullSource, std::size_t... Orders>
void check_packed_derivatives(const Source&     source,
                              const FullSource& full_source,
                              std::index_sequence<Orders...>)
{
    constexpr auto base_rank = Base::symmetric_result_rank;
    using Bundle             = libewald::SpatialDerivativeBundle<Base, 4>;
    using Layout             = typename Bundle::result_layout;
    static_assert(Bundle::result_type::size == Layout::component_count);
    const Base                  base(0.7);
    const Bundle                bundle(base);
    libewald::Tensor<double, 3> r;
    r(0)   = 0.7;
    r(1)   = -0.3;
    r(2)   = 0.4;
    auto k = r;
    // Exercise reciprocal coordinate planes: reconstruction must not divide by k.
    k(0)                            = 0;
    const auto real                 = bundle.contract(kernel_test::real_space(bundle, r), source);
    const auto self                 = bundle.contract(kernel_test::self(bundle), source);
    const auto reciprocal           = kernel_test::reciprocal_space(bundle, k);
    const auto reciprocal_real      = bundle.contract(reciprocal.real, source);
    const auto reciprocal_imaginary = bundle.contract(reciprocal.imaginary, source);
    typename Base::zero_mode_context_type context;
    context.volume                = 10;
    context.external_permittivity = 1;
    context.total_dipole(0)       = 0.3;
    const auto zero               = kernel_test::zero_mode(bundle, context);

    const auto check = [&]<std::size_t Order>()
    {
        constexpr auto rank = base_rank + Order;
        using Kernel        = typename Base::template spatial_derivative_kernel<Order>;
        using Cartesian     = libewald::CartesianMultipoleKernel<Base::multipole_order, rank>;
        const Kernel    kernel(0.7);
        const Cartesian cartesian(0.7);
        const auto      op = kernel_test::real_space(kernel, r);
        static_assert(decltype(op)::size == Kernel::result_type::size * Source::size);
        const auto value = kernel.contract(op, source);
        const auto expected =
            libewald::contract(kernel_test::real_space(cartesian, r), full_source);
        require_symmetric_close<rank>(value, expected);
        require_symmetric_close<rank>(
            kernel.contract(kernel_test::self(kernel), source),
            libewald::contract(kernel_test::self(cartesian), full_source));
        require_symmetric_close<rank>(kernel_test::zero_mode(kernel, context),
                                      kernel_test::zero_mode(cartesian, context));
        require_close(kernel.contract(op, source, libewald::make_contraction_layout(op, source)),
                      value);
        const auto reciprocal_op        = kernel_test::reciprocal_space(kernel, k);
        const auto cartesian_reciprocal = kernel_test::reciprocal_space(cartesian, k);
        typename Kernel::result_type rec_real{}, rec_imaginary{};
        if constexpr (libewald::detail::SplitComplexOperatorType<decltype(reciprocal_op)>)
        {
            rec_imaginary = kernel.contract(reciprocal_op.imaginary, source);
            require_symmetric_close<rank>(
                rec_imaginary, libewald::contract(cartesian_reciprocal.imaginary, full_source));
        }
        else
        {
            rec_real = kernel.contract(reciprocal_op, source);
            require_symmetric_close<rank>(rec_real,
                                          libewald::contract(cartesian_reciprocal, full_source));
        }
        const auto self_value = kernel.contract(kernel_test::self(kernel), source);
        const auto zero_value = kernel_test::zero_mode(kernel, context);
        for (std::size_t i = 0; i < Kernel::result_type::size; ++i)
        {
            const auto offset = Layout::template offset<Order> + i;
            REQUIRE(real.data()[offset] == Catch::Approx(value.data()[i]).margin(2e-10));
            REQUIRE(self.data()[offset] == Catch::Approx(self_value.data()[i]).margin(2e-10));
            REQUIRE(zero.data()[offset] == Catch::Approx(zero_value.data()[i]).margin(2e-10));
            REQUIRE(reciprocal_real.data()[offset] ==
                    Catch::Approx(rec_real.data()[i]).margin(2e-10));
            REQUIRE(reciprocal_imaginary.data()[offset] ==
                    Catch::Approx(rec_imaginary.data()[i]).margin(2e-10));
        }
        // Every Cartesian permutation maps to the same stored bundle component.
        for (std::size_t i = 0; i < decltype(expected)::size; ++i)
        {
            auto derivative = i % libewald::detail::spatial_derivative::power_of_three<Order>();
            libewald::SpatialDerivativeIndex counts{};
            for (std::size_t d = 0; d < Order; ++d)
            {
                if (derivative % 3 == 0) ++counts.x;
                if (derivative % 3 == 1) ++counts.y;
                if (derivative % 3 == 2) ++counts.z;
                derivative /= 3;
            }
            const auto component =
                i / libewald::detail::spatial_derivative::power_of_three<Order>();
            REQUIRE(real.data()[Layout::component_for(component, counts)] ==
                    Catch::Approx(expected.data()[i]).margin(2e-10));
        }

        const libewald::StrainDerivativeKernel strain(kernel);
        const libewald::StrainDerivativeKernel cartesian_strain(cartesian);
        static_assert(decltype(strain)::result_type::size == Kernel::result_type::size * 9);
        const auto strain_value = strain.contract(kernel_test::real_space(strain, r), source);
        const auto full_strain =
            cartesian_strain.contract(kernel_test::real_space(cartesian_strain, r), full_source);
        for (std::size_t i = 0; i < decltype(expected)::size; ++i)
            for (std::size_t ab = 0; ab < 9; ++ab)
                REQUIRE(
                    strain_value
                        .data()[libewald::SymmetricCartesianLayout<rank>::from_cartesian(i) * 9 +
                                ab] == Catch::Approx(full_strain.data()[i * 9 + ab]).margin(2e-9));
    };
    (check.template operator()<Orders>(), ...);
}
}  // namespace

TEST_CASE("Symmetric and tesseral results retain full field symmetry through bundles",
          "[multipole][derivatives][strain]")
{
    using Symmetric = libewald::SymmetricMultipoleKernel<2, 1>;
    using Tesseral  = libewald::TesseralMultipoleKernel<2, 1>;
    static_assert(std::same_as<Symmetric::result_type, Tesseral::result_type>);
    static_assert(libewald::SpatialDerivativeBundle<Symmetric, 4>::result_type::size == 55);
    static_assert(libewald::SpatialDerivativeBundle<Tesseral, 4>::result_type::size == 55);
    Symmetric::source_type symmetric;
    Tesseral::source_type  tesseral;
    for (std::size_t i = 0; i < symmetric.size; ++i) symmetric(i) = 0.2 * (i + 1);
    for (std::size_t i = 0; i < tesseral.size; ++i) tesseral(i) = 0.3 * (i + 1);
    check_packed_derivatives<Symmetric>(symmetric,
                                        libewald::multipole::expand_symmetric<2>(symmetric),
                                        std::make_index_sequence<5>{});
    check_packed_derivatives<Tesseral>(
        tesseral, libewald::multipole::expand_tesseral<2>(tesseral), std::make_index_sequence<5>{});
}

TEST_CASE("Packed bundles support scalar sources and nonzero base derivative order",
          "[multipole][derivatives]")
{
    libewald::Tensor<double> charge;
    charge() = 0.8;
    check_packed_derivatives<libewald::SymmetricMultipoleKernel<0, 1>>(
        charge, charge, std::make_index_sequence<5>{});
    check_packed_derivatives<libewald::TesseralMultipoleKernel<0, 2>>(
        charge, charge, std::make_index_sequence<5>{});
    libewald::SymmetricMultipoleKernel<1, 1>::source_type dipole;
    dipole(0) = 0.2;
    dipole(1) = -0.5;
    dipole(2) = 0.3;
    check_packed_derivatives<libewald::SymmetricMultipoleKernel<1, 1>>(
        dipole, dipole, std::make_index_sequence<5>{});
}

#ifdef LIBEWALD_HAS_FFTW
TEST_CASE("Packed derivative bundles preserve direct and PME evaluations",
          "[multipole][derivatives][pme]")
{
    using Cartesian =
        libewald::SpatialDerivativeBundle<libewald::CartesianMultipoleKernel<1, 1>, 4>;
    using Symmetric =
        libewald::SpatialDerivativeBundle<libewald::SymmetricMultipoleKernel<1, 1>, 4>;
    using Tesseral = libewald::SpatialDerivativeBundle<libewald::TesseralMultipoleKernel<1, 1>, 4>;
    libewald::TensorField<double, 3> positions(2), sources(2), tesseral_sources(2);
    positions(1, 0) = 1.2;
    positions(1, 1) = 0.4;
    positions(1, 2) = -0.3;
    for (std::size_t p = 0; p < 2; ++p)
    {
        for (std::size_t a = 0; a < 3; ++a) sources(p, a) = (p ? -0.2 : 0.3) * (a + 1);
        const auto tesseral = libewald::multipole::pack_tesseral<1>(sources[p]);
        for (std::size_t a = 0; a < 3; ++a) tesseral_sources(p, a) = tesseral(a);
    }
    libewald::Tensor<double, 3, 3> lattice;
    for (std::size_t a = 0; a < 3; ++a) lattice(a, a) = 6;
    const libewald::PeriodicCell<double> cell(lattice);
    const libewald::EwaldCutoffs<double> cutoffs{2.0, 2.01};
    const libewald::GridShape            grid{8, 8, 8};
    Cartesian::zero_mode_context_type    context;
    context.volume                = cell.volume();
    context.external_permittivity = 1;
    context.total_dipole(0)       = 0.1;
    const Cartesian cartesian(libewald::CartesianMultipoleKernel<1, 1>(0.7));
    const Symmetric symmetric(libewald::SymmetricMultipoleKernel<1, 1>(0.7));
    const Tesseral  tesseral(libewald::TesseralMultipoleKernel<1, 1>(0.7));
    for (bool mesh : {false, true})
    {
        const auto evaluate = [&](const auto& kernel, const auto& input)
        {
            if (mesh)
                return test_support::mesh(cell,
                                          kernel,
                                          positions,
                                          input,
                                          cutoffs,
                                          grid,
                                          context,
                                          libewald::FftwBackend<>{1});
            return test_support::direct(cell, kernel, positions, input, cutoffs, context);
        };
        const auto expected  = evaluate(cartesian, sources);
        const auto packed    = evaluate(symmetric, sources);
        const auto spherical = evaluate(tesseral, tesseral_sources);
        for (std::size_t p = 0; p < 2; ++p)
            for (std::size_t a = 0; a < 3; ++a)
                for (std::size_t c = 0; c < Cartesian::channel_count; ++c)
                {
                    const auto index = Symmetric::result_layout::component_for(
                        a, libewald::SpatialDerivativeLayout<4>::channel_index(c));
                    REQUIRE(packed(p, index) == Catch::Approx(expected(p, a, c)).margin(1e-10));
                    REQUIRE(spherical(p, index) == Catch::Approx(expected(p, a, c)).margin(1e-10));
                }
    }
}
#endif

TEST_CASE("Packed field operators retain conversion, strides and reciprocal strain",
          "[multipole][contraction][strain]")
{
    using Cartesian = libewald::CartesianMultipoleKernel<2, 3>;
    using Symmetric = libewald::SymmetricMultipoleKernel<2, 3>;
    using Tesseral  = libewald::TesseralMultipoleKernel<2, 3>;
    libewald::Tensor<double, 3> r;
    r(0) = 0.7;
    r(1) = -0.3;
    r(2) = 0.4;
    const Cartesian cartesian(0.7);
    const Symmetric symmetric(0.7);
    const Tesseral  tesseral(0.7);
    require_close(
        kernel_test::real_space(symmetric, r),
        libewald::multipole::pack_symmetric_operator<3, 2>(kernel_test::real_space(cartesian, r)));
    require_close(
        kernel_test::real_space(tesseral, r),
        libewald::multipole::pack_tesseral_operator<3, 2>(kernel_test::real_space(cartesian, r)));
    std::array<double, 12>          storage{};
    libewald::TensorView<double, 6> source(storage.data(), {2});
    for (std::size_t i = 0; i < 6; ++i) source(i) = 0.2 * (i + 1);
    const auto full_source = libewald::multipole::expand_symmetric<2>(source);
    const auto op          = kernel_test::real_space(symmetric, r);
    require_symmetric_close<3>(
        symmetric.contract(op, source, libewald::make_contraction_layout(op, source)),
        libewald::contract(kernel_test::real_space(cartesian, r), full_source));
    const auto tesseral_source  = libewald::multipole::pack_tesseral<2>(full_source);
    const auto traceless_source = libewald::multipole::expand_tesseral<2>(tesseral_source);
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = 0; b < 3; ++b)
        {
            const auto full = kernel_test::reciprocal_space_strain(cartesian, r, a, b).imaginary;
            require_symmetric_close<3>(
                symmetric.contract(
                    kernel_test::reciprocal_space_strain(symmetric, r, a, b).imaginary, source),
                libewald::contract(full, full_source));
            require_symmetric_close<3>(
                tesseral.contract(kernel_test::reciprocal_space_strain(tesseral, r, a, b).imaginary,
                                  tesseral_source),
                libewald::contract(full, traceless_source));
        }
}

namespace
{
template <std::size_t Rank, class Real>
void check_grouped_radial_polynomials()
{
    using namespace libewald;
    namespace packed = multipole::detail;
    // Include axial vectors, both signs, a near-field point, and strong screening.
    const double coordinates[][3] = {
        {0.7, -0.4, 0.9}, {0., 0., 1.3}, {0.12, -0.2, 0.3}, {2.1, 1.7, -2.3}};
    for (double alpha : {0.15, 0.7, 1.8})
        for (const auto& coordinate : coordinates)
        {
            Tensor<Real, 3>        r;
            Tensor<long double, 3> reference_r;
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                r(axis)           = static_cast<Real>(coordinate[axis]);
                reference_r(axis) = r(axis);
            }
            const auto prepared = packed::prepare_short_range<Rank>(static_cast<Real>(alpha), r);
            const auto actual   = packed::unique_short_range_derivatives<Rank>(
                prepared,
                std::make_index_sequence<SymmetricCartesianLayout<Rank>::component_count>{});
            // Retain the independent recursive implementation as the reference,
            // evaluated in extended precision to expose regrouping/cancellation errors.
            const auto reference_prepared = packed::prepare_short_range<Rank>(
                static_cast<long double>(static_cast<Real>(alpha)), reference_r);
            for (std::size_t c = 0; c < actual.size(); ++c)
            {
                const auto indices  = packed::canonical_symmetric_indices<Rank>(c);
                const auto expected = detail::short_range_cartesian_component<Rank>(
                    reference_r, reference_prepared.radial, indices);
                const double tolerance = std::same_as<Real, float> ? 2.e-4 : 2.e-11;
                CAPTURE(Rank, alpha, c, expected, actual[c]);
                REQUIRE(std::abs(static_cast<long double>(actual[c]) - expected) <=
                        tolerance * std::max(1.L, std::abs(expected)));
            }
        }
}
}  // namespace

TEST_CASE("Grouped radial polynomials match independent derivative pairings", "[multipole][radial]")
{
    constexpr auto xxxx = libewald::multipole::detail::radial_polynomial_terms<4, 0>();
    STATIC_REQUIRE(xxxx.size() == 3);
    STATIC_REQUIRE(xxxx[0].coefficient == 16);
    STATIC_REQUIRE(xxxx[1].coefficient == 48);
    STATIC_REQUIRE(xxxx[2].coefficient == 12);
    check_grouped_radial_polynomials<0, double>();
    check_grouped_radial_polynomials<3, double>();
    check_grouped_radial_polynomials<5, double>();
    check_grouped_radial_polynomials<9, double>();
    check_grouped_radial_polynomials<11, double>();
    check_grouped_radial_polynomials<9, float>();
}
