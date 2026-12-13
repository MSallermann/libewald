#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>

namespace
{

struct ScalarKernel
{
    using coordinate_type                = libewald::Tensor<double, 3>;
    using source_type                    = libewald::Tensor<double>;
    using result_type                    = libewald::Tensor<double>;
    using real_space_operator_type       = libewald::Tensor<double>;
    using reciprocal_space_operator_type = libewald::SplitComplexOperator<libewald::Tensor<double>>;
    using self_operator_type             = libewald::Tensor<double>;

    struct zero_mode_context_type
    {
        source_type total_source;
    };

    real_space_operator_type real_space(const coordinate_type& displacement) const noexcept
    {
        real_space_operator_type result;
        result() = displacement(0);
        return result;
    }

    reciprocal_space_operator_type reciprocal_space(
        const coordinate_type& wavevector) const noexcept
    {
        reciprocal_space_operator_type result;
        result.real()      = wavevector(0);
        result.imaginary() = wavevector(1);
        return result;
    }

    self_operator_type self() const noexcept
    {
        self_operator_type result;
        result() = 0.5;
        return result;
    }

    result_type zero_mode(const zero_mode_context_type& context) const noexcept
    {
        return context.total_source;
    }
};

struct MissingSelfKernel : ScalarKernel
{
    void self() const = delete;
};

struct ThrowingKernel : ScalarKernel
{
    self_operator_type self() const { return {}; }
};

struct MissingZeroModeKernel : ScalarKernel
{
    void zero_mode(const zero_mode_context_type&) const = delete;
};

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

    REQUIRE(kernel.real_space(coordinate)() == 2.0);
    REQUIRE(kernel.reciprocal_space(coordinate).real() == 2.0);
    REQUIRE(kernel.reciprocal_space(coordinate).imaginary() == 3.0);
    REQUIRE(kernel.self()() == 0.5);

    ScalarKernel::zero_mode_context_type zero_mode_context;
    zero_mode_context.total_source() = 4.0;
    REQUIRE(kernel.zero_mode(zero_mode_context)() == 4.0);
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

    const auto packed_operator = bundle.real_space(displacement);
    const auto packed_value    = bundle.contract(packed_operator, source);
    const auto first           = Base{0.7}.real_space(displacement);
    const auto first_value     = libewald::contract(first, source);
    REQUIRE(packed_value(0, 0) == Catch::Approx(first_value(0)));
    REQUIRE(packed_value(1, 0) == Catch::Approx(first_value(1)));
    REQUIRE(packed_value(2, 0) == Catch::Approx(first_value(2)));

    const auto first_derivative = Base{0.7}.template spatial_derivative<1>();
    const auto derivative_value = libewald::detail::contract_with_kernel(
        first_derivative, first_derivative.real_space(displacement), source);
    REQUIRE(packed_value(0, 1) == Catch::Approx(derivative_value(0, 0)));
    REQUIRE(packed_value(1, 1) == Catch::Approx(derivative_value(1, 0)));
    REQUIRE(packed_value(2, 1) == Catch::Approx(derivative_value(2, 0)));

    libewald::Tensor<double, 3> wavevector;
    wavevector(0)         = 1.1;
    wavevector(1)         = -0.8;
    wavevector(2)         = 0.5;
    const auto reciprocal = bundle.reciprocal_space(wavevector);
    const auto base       = Base{0.7}.reciprocal_space(wavevector);
    const auto base_value =
        libewald::detail::contract_with_kernel(Base{0.7}, base.imaginary, source);
    const auto x_value = bundle.contract(reciprocal.real, source);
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

    const auto       op       = bundle.real_space(displacement);
    const auto       response = bundle.contract(op, direction);
    constexpr double step     = 1.0e-6;
    auto             plus     = source;
    auto             minus    = source;
    plus(0) += step;
    minus(0) -= step;
    const auto plus_value  = bundle.contract(op, plus);
    const auto minus_value = bundle.contract(op, minus);
    for (std::size_t component = 0; component < response.size; ++component)
        REQUIRE(response.data()[component] ==
                Catch::Approx((plus_value.data()[component] - minus_value.data()[component]) /
                              (2.0 * step)));
}
