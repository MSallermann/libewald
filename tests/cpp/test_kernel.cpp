#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>

#include "../common/kernel_value.hpp"

namespace
{

struct ScalarKernel
{
    using coordinate_type = libewald::Tensor<double, 3>;
    using source_type     = libewald::Tensor<double>;
    using result_type     = libewald::Tensor<double>;
    LIBEWALD_HOST_DEVICE constexpr bool zero_mode_is_uniform() const noexcept { return true; }

    constexpr auto source_shape() const noexcept { return source_type::extents; }
    constexpr auto result_shape() const noexcept { return result_type::extents; }

    struct zero_mode_context_type
    {
        source_type total_source;
    };

    template <class Source>
    LIBEWALD_HOST_DEVICE result_type evaluate_real_space(const coordinate_type& r,
                                                         const Source&          source) const
    {
        result_type result;
        result() = r(0) * source();
        return result;
    }
    LIBEWALD_HOST_DEVICE auto prepare_reciprocal_space(const coordinate_type& k) const
    {
        libewald::DenseReciprocalOperator<result_type, result_type> result;
        result.real()      = k(0);
        result.imaginary() = k(1);
        return result;
    }

    auto prepare_self() const noexcept
    {
        libewald::DenseOperator<result_type, result_type> result;
        result.coefficients() = 0.5;
        return result;
    }

    void zero_mode(const zero_mode_context_type&                  context,
                   const coordinate_type&                         position,
                   libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, context.total_source);
    }
};

struct MissingSelfKernel : ScalarKernel
{
    void prepare_self() const = delete;
};

struct ThrowingKernel : ScalarKernel
{
    auto prepare_self() const { return libewald::ZeroOperator<result_type>{}; }
};

struct MissingZeroModeKernel : ScalarKernel
{
    void zero_mode(const zero_mode_context_type&) const = delete;
};

struct MissingZeroModeUniformityKernel : ScalarKernel
{
    bool zero_mode_is_uniform() const noexcept = delete;
};

static_assert(!libewald::EwaldKernel<MissingZeroModeUniformityKernel>);
static_assert(libewald::EwaldKernel<ScalarKernel>);
static_assert(!libewald::EwaldKernel<MissingSelfKernel>);
static_assert(!libewald::EwaldKernel<ThrowingKernel>);
static_assert(!libewald::EwaldKernel<MissingZeroModeKernel>);

}  // namespace

TEST_CASE("An Ewald kernel provides all required analytical contributions", "[kernel]")
{
    ScalarKernel                  kernel;
    ScalarKernel::coordinate_type coordinate;
    coordinate(0) = 2.0;
    coordinate(1) = 3.0;

    REQUIRE(kernel_test::real_space(kernel, coordinate)() == 2.0);
    REQUIRE(kernel.prepare_reciprocal_space(coordinate).real() == 2.0);
    REQUIRE(kernel.prepare_reciprocal_space(coordinate).imaginary() == 3.0);
    REQUIRE(kernel_test::self(kernel)() == 0.5);

    ScalarKernel::zero_mode_context_type zero_mode_context;
    zero_mode_context.total_source() = 4.0;
    REQUIRE(kernel_test::zero_mode(kernel, zero_mode_context)() == 4.0);
}

TEST_CASE("Spatial derivative bundles pack symmetric channels and reuse i-k factors",
          "[kernel][derivatives]")
{
    using Base   = libewald::CartesianMultipoleKernel<0, 1>;
    using Bundle = libewald::SpatialDerivativeBundle<Base, 2>;
    using Layout = libewald::SpatialDerivativeLayout<2>;
    static_assert(!libewald::SpatialDerivativeProvider<ScalarKernel, 1>);
    static_assert(libewald::SpatialDerivativeProvider<Base, 2>);
    static_assert(Bundle::channel_count == 10);
    static_assert(Layout::channel_count == Bundle::channel_count);
    static_assert(Layout::channel_index(4) == libewald::SpatialDerivativeIndex{2, 0, 0});
    static_assert(Layout::channel_order(9) == 2);
    static_assert(Layout::channel_for({0, 0, 0}) == 0);
    static_assert(Layout::channel_for({1, 0, 0}) == 1);
    static_assert(Layout::channel_for({1, 1, 0}) == 5);
    static_assert(Layout::channel_for({2, 0, 0}) == 4);
    static_assert(Layout::channel_for({0, 0, 3}) == Layout::invalid_channel);
    static_assert(libewald::EwaldKernel<Bundle>);

    Bundle                      bundle(Base{0.7});
    libewald::Tensor<double, 3> displacement;
    displacement(0) = 0.7;
    displacement(1) = -0.3;
    displacement(2) = 0.4;
    libewald::Tensor<double> source;
    source() = 1.3;

    const auto packed_value = bundle.evaluate_real_space(displacement, source);
    const auto first        = kernel_test::real_space(Base{0.7}, displacement);
    const auto first_value  = libewald::contract(first, source);
    REQUIRE(packed_value(0, 0) == Catch::Approx(first_value(0)));
    REQUIRE(packed_value(1, 0) == Catch::Approx(first_value(1)));
    REQUIRE(packed_value(2, 0) == Catch::Approx(first_value(2)));

    const auto first_derivative = Base{0.7}.template spatial_derivative<1>();
    const auto derivative_value = kernel_test::contract(
        first_derivative, kernel_test::real_space(first_derivative, displacement), source);
    REQUIRE(packed_value(0, 1) == Catch::Approx(derivative_value(0, 0)));
    REQUIRE(packed_value(1, 1) == Catch::Approx(derivative_value(1, 0)));
    REQUIRE(packed_value(2, 1) == Catch::Approx(derivative_value(2, 0)));

    libewald::Tensor<double, 3> wavevector;
    wavevector(0)         = 1.1;
    wavevector(1)         = -0.8;
    wavevector(2)         = 0.5;
    const auto reciprocal = bundle.prepare_reciprocal_space(wavevector);
    const auto base       = kernel_test::reciprocal_space(Base{0.7}, wavevector);
    const auto base_value = kernel_test::contract(Base{0.7}, base.imaginary, source);
    const auto x_value    = reciprocal.apply(source, Base::source_type{}).real;
    REQUIRE(x_value(0, 1) == Catch::Approx(-wavevector(0) * base_value(0)));
    REQUIRE(x_value(1, 1) == Catch::Approx(-wavevector(0) * base_value(1)));
    REQUIRE(x_value(2, 1) == Catch::Approx(-wavevector(0) * base_value(2)));
}

TEST_CASE("Spatial derivative bundles retain source-component directional derivatives",
          "[kernel][derivatives]")
{
    using Base   = libewald::CartesianMultipoleKernel<1, 1>;
    using Bundle = libewald::SpatialDerivativeBundle<Base, 1>;

    Bundle                      bundle(Base{0.7});
    libewald::Tensor<double, 3> displacement;
    displacement(0) = 0.7;
    displacement(1) = -0.3;
    displacement(2) = 0.4;
    libewald::Tensor<double, 3> source;
    source(0) = 0.2;
    source(1) = -0.5;
    source(2) = 0.8;
    libewald::Tensor<double, 3> direction;
    direction(0) = 1.0;
    direction(1) = 0.0;
    direction(2) = 0.0;

    const auto       response = bundle.evaluate_real_space(displacement, direction);
    constexpr double step     = 1.0e-6;
    auto             plus     = source;
    auto             minus    = source;
    plus(0) += step;
    minus(0) -= step;
    const auto plus_value  = bundle.evaluate_real_space(displacement, plus);
    const auto minus_value = bundle.evaluate_real_space(displacement, minus);
    for (std::size_t component = 0; component < response.size; ++component)
        REQUIRE(response.data()[component] ==
                Catch::Approx((plus_value.data()[component] - minus_value.data()[component]) /
                              (2.0 * step)));
}

#include <libewald/ewald/strain.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <libewald/kernels/yukawa.hpp>

TEST_CASE("Scalar pair evaluation applies arbitrary source charges", "[kernel][output]")
{
    const auto check_scalar_pair = [](const auto& kernel, double unit_potential)
    {
        using Kernel = std::remove_cvref_t<decltype(kernel)>;
        typename Kernel::coordinate_type r;
        r(0) = 2.0;
        for (double charge : {-2.5, 0.0, 1.0, 3.0})
        {
            typename Kernel::source_type source;
            source() = charge;
            REQUIRE(kernel.evaluate_real_space(r, source.view())() ==
                    Catch::Approx(charge * unit_potential));
        }
    };
    check_scalar_pair(libewald::CoulombPotentialKernel<>(0.7), std::erfc(1.4) / 2.0);
    check_scalar_pair(
        libewald::YukawaChargeKernel<>(0.7, 0.4),
        (std::exp(0.8) * std::erfc(1.4 + 0.4 / 1.4) + std::exp(-0.8) * std::erfc(1.4 - 0.4 / 1.4)) /
            4.0);
}

namespace
{
struct MissingEvaluationKernel : ScalarKernel
{
    void evaluate_real_space() const      = delete;
    void prepare_reciprocal_space() const = delete;
};
// Missing required field/map methods are rejected.
static_assert(!libewald::EwaldKernel<MissingEvaluationKernel>);
}  // namespace

namespace
{
// A full-rank two-component Fourier symbol with no pair/operator-builder API.
// This synthetic provider tests the protocol rather than an Ewald splitting.
template <std::size_t Order>
struct MatrixDerivativeKernel
{
    static_assert(Order <= 1);
    using coordinate_type = libewald::Tensor<double, 3>;
    using source_type     = libewald::Tensor<double, 2>;
    using result_type =
        std::conditional_t<Order == 0, libewald::Tensor<double, 2>, libewald::Tensor<double, 2, 3>>;
    using zero_mode_context_type = int;
    template <std::size_t D>
    using spatial_derivative_kernel = MatrixDerivativeKernel<Order + D>;
    int* applications;
    template <std::size_t D>
    auto spatial_derivative() const noexcept
    {
        return spatial_derivative_kernel<D>{applications};
    }
    auto source_shape() const noexcept { return source_type::extents; }
    auto result_shape() const noexcept { return result_type::extents; }
    bool zero_mode_is_uniform() const noexcept { return true; }
    template <class Source>
    result_type evaluate_real_space(const coordinate_type&, const Source&) const
    {
        return {};
    }
    auto prepare_self() const noexcept { return libewald::ZeroOperator<result_type>{}; }
    void zero_mode(const int&,
                   const coordinate_type&,
                   libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, result_type{});
    }
    struct FourierMap
    {
        int*            applications;
        coordinate_type k;
        template <class Source>
        auto apply(const Source& sr, const Source& si) const
        {
            ++*applications;
            const double real[2] = {2 * sr(0) + .4 * sr(1), .4 * sr(0) + sr(1)};
            const double imag[2] = {2 * si(0) + .4 * si(1), .4 * si(0) + si(1)};
            libewald::SplitComplexOperator<result_type> result{};
            for (std::size_t c = 0; c < 2; ++c)
                if constexpr (Order == 0)
                {
                    result.real(c)      = real[c];
                    result.imaginary(c) = imag[c];
                }
                else
                    for (std::size_t a = 0; a < 3; ++a)
                    {
                        result.real(c, a)      = -k(a) * imag[c];
                        result.imaginary(c, a) = k(a) * real[c];
                    }
            return result;
        }
    };
    auto prepare_reciprocal_space(const coordinate_type& k) const
    {
        return FourierMap{applications, k};
    }
};
}  // namespace

TEST_CASE("Derivative bundles apply a full-rank Fourier map once", "[kernel][derivatives]")
{
    int                                                                   applications = 0;
    const MatrixDerivativeKernel<0>                                       kernel{&applications};
    const libewald::SpatialDerivativeBundle<MatrixDerivativeKernel<0>, 1> bundle(kernel);
    MatrixDerivativeKernel<0>::coordinate_type                            k;
    k(0) = 0;
    k(1) = -.3;
    k(2) = .6;
    MatrixDerivativeKernel<0>::source_type sr, si;
    sr(0)            = 1;
    sr(1)            = 2;
    si(0)            = -3;
    si(1)            = 4;
    const auto value = bundle.prepare_reciprocal_space(k).apply(sr, si);
    REQUIRE(applications == 1);
    const auto base     = kernel.prepare_reciprocal_space(k).apply(sr, si);
    const auto gradient = kernel.spatial_derivative<1>().prepare_reciprocal_space(k).apply(sr, si);
    for (std::size_t c = 0; c < 2; ++c)
    {
        REQUIRE(value.real(c, 0) == Catch::Approx(base.real(c)));
        REQUIRE(value.imaginary(c, 0) == Catch::Approx(base.imaginary(c)));
        for (std::size_t a = 0; a < 3; ++a)
        {
            REQUIRE(value.real(c, a + 1) == Catch::Approx(gradient.real(c, a)));
            REQUIRE(value.imaginary(c, a + 1) == Catch::Approx(gradient.imaginary(c, a)));
        }
    }
}
