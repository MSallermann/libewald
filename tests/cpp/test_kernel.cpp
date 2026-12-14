#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>

#include "../common/kernel_value.hpp"
#include "../common/prepared_kernel.hpp"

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

    using real_space_operator_type       = libewald::Tensor<double>;
    using reciprocal_space_operator_type = libewald::SplitComplexOperator<libewald::Tensor<double>>;
    using self_operator_type             = libewald::Tensor<double>;

    struct zero_mode_context_type
    {
        source_type total_source;
    };

    template <class Source>
    LIBEWALD_HOST_DEVICE result_type evaluate_real_space(const coordinate_type& r,
                                                         const Source&          source) const
    {
        real_space_operator_type op;
        real_space(r, libewald::detail::kernel_output(op));
        return libewald::detail::contract_with_kernel(*this, op, source);
    }
    LIBEWALD_HOST_DEVICE auto prepare_reciprocal_space(const coordinate_type& k) const
    {
        return kernel_test::prepare_operator_reference(*this, k);
    }
    void real_space(
        const coordinate_type&                                      displacement,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        real_space_operator_type result;
        result() = displacement(0);
        libewald::detail::write_kernel_output(output, result);
    }

    void reciprocal_space(
        const coordinate_type&                                            wavevector,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        reciprocal_space_operator_type result;
        result.real()      = wavevector(0);
        result.imaginary() = wavevector(1);
        libewald::detail::write_kernel_output(output, result);
    }

    void self(libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        self_operator_type result;
        result() = 0.5;
        libewald::detail::write_kernel_output(output, result);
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
    void self() const = delete;
};

struct ThrowingKernel : ScalarKernel
{
    void self(libewald::detail::kernel_output_t<self_operator_type> output) const
    {
        libewald::detail::write_kernel_output(output, self_operator_type{});
    }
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
    REQUIRE(kernel_test::reciprocal_space(kernel, coordinate).real() == 2.0);
    REQUIRE(kernel_test::reciprocal_space(kernel, coordinate).imaginary() == 3.0);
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
    const auto derivative_value = libewald::detail::contract_with_kernel(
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
    const auto base_value =
        libewald::detail::contract_with_kernel(Base{0.7}, base.imaginary, source);
    const auto x_value = reciprocal.apply(source, Base::source_type{}).real;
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

namespace
{
template <class Kernel>
concept ReturningRealSpace =
    requires(const Kernel& k, const typename Kernel::coordinate_type& r) { k.real_space(r); };
template <class Kernel>
concept ReturningSelf = requires(const Kernel& k) { k.self(); };
static_assert(!ReturningRealSpace<libewald::CartesianMultipoleKernel<1, 1>>);
static_assert(!ReturningSelf<libewald::CartesianMultipoleKernel<1, 1>>);

// Include negative output strides and padding: output views must be overwritten,
// including entries whose mathematical value is zero.
template <class Kernel>
void check_operator_output(const Kernel& kernel)
{
    static_assert(libewald::EwaldKernel<Kernel>);
    using Op   = typename Kernel::real_space_operator_type;
    using Real = typename Op::value_type;
    typename Kernel::coordinate_type r;
    r(0)                                    = Real{0.7};
    r(1)                                    = Real{-0.3};
    r(2)                                    = Real{0.5};
    const auto                     expected = kernel_test::real_space(kernel, r);
    std::array<Real, 2 * Op::size> storage;
    storage.fill(Real{123});
    auto strides = expected.strides();
    for (auto& stride : strides) stride *= -2;
    using View = decltype(std::declval<Op&>().view());
    View output(storage.data() + 2 * (Op::size - 1), strides);
    kernel.real_space(r, output);
    for (std::size_t c = 0; c < Op::size; ++c)
    {
        REQUIRE(storage[2 * (Op::size - 1 - c)] == expected.data()[c]);
        REQUIRE(storage[2 * c + 1] == Real{123});
    }
    const auto source_shape = kernel.source_shape();
    const auto result_shape = kernel.result_shape();
    REQUIRE(source_shape == Kernel::source_type::extents);
    REQUIRE(result_shape == Kernel::result_type::extents);
    // Reusing a nonzero destination must not turn overwrite into accumulation.
    kernel.real_space(r, output);
    for (std::size_t c = 0; c < Op::size; ++c)
        REQUIRE(storage[2 * (Op::size - 1 - c)] == expected.data()[c]);
}
}  // namespace

TEST_CASE("Built-in kernels share allocation-free output evaluation", "[kernel][output]")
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
    check_operator_output(libewald::CartesianMultipoleKernel<0, 0>(0.7));
    check_operator_output(libewald::CartesianMultipoleKernel<2, 1>(0.7));
    check_operator_output(libewald::SymmetricMultipoleKernel<2, 2>(0.7));
    check_operator_output(libewald::TesseralMultipoleKernel<2, 2>(0.7));
}

namespace
{
struct OperatorOnlyKernel : ScalarKernel
{
    void evaluate_real_space() const      = delete;
    void prepare_reciprocal_space() const = delete;
};
// Legacy operator methods cannot satisfy the required pair/Fourier interface.
static_assert(!libewald::EwaldKernel<OperatorOnlyKernel>);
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
    using self_operator_type     = std::conditional_t<Order == 0,
                                                      libewald::Tensor<double, 2, 2>,
                                                      libewald::Tensor<double, 2, 3, 2>>;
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
    void self(libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(output, self_operator_type{});
    }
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
