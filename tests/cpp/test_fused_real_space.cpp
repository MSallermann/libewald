#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/core/reciprocal_operator.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <stdexcept>
#include <vector>

#include "../common/kernel_value.hpp"

namespace
{
template <class Kernel, std::size_t MaxOrder, class Source>
auto operator_reference(const libewald::SpatialDerivativeBundle<Kernel, MaxOrder>& bundle,
                        const typename Kernel::coordinate_type&                    r,
                        const Source&                                              source)
{
    typename libewald::SpatialDerivativeBundle<Kernel, MaxOrder>::result_type result{};
    [&]<std::size_t... Order>(std::index_sequence<Order...>)
    {
        const auto one = [&]<std::size_t D>()
        {
            const auto derivative = [&]
            {
                if constexpr (D == 0)
                    return bundle.kernel();
                else
                    return bundle.kernel().template spatial_derivative<D>();
            }();
            const auto value = libewald::detail::contract_with_kernel(
                derivative, kernel_test::real_space(derivative, r), source);
            libewald::detail::spatial_derivative::pack_derivative<
                decltype(result),
                MaxOrder,
                D,
                libewald::detail::spatial_derivative::symmetric_rank<Kernel>>(result, value);
        };
        (one.template operator()<Order>(), ...);
    }(std::make_index_sequence<MaxOrder + 1>{});
    return result;
}

template <class Kernel, std::size_t Order = 2>
void check_fused_pair()
{
    using Real   = typename Kernel::scalar_type;
    using Bundle = libewald::SpatialDerivativeBundle<Kernel, Order>;
    typename Kernel::source_type source;
    for (std::size_t i = 0; i < source.size; ++i) source.data()[i] = Real(std::sin(0.7 * (i + 1)));
    // Deliberately nonsymmetric Cartesian entries and noncontiguous storage.
    std::vector<Real> storage(source.size * 2);
    for (std::size_t i = 0; i < source.size; ++i) storage[i * 2] = source.data()[i];
    auto strides = source.view().strides();
    for (auto& stride : strides) stride *= 2;
    const decltype(source.view()) strided(storage.data(), strides);
    for (auto convention : {libewald::MultipoleKernelConvention::physical_potential,
                            libewald::MultipoleKernelConvention::raw_derivative})
    {
        libewald::MultipoleOptions options;
        options.source_convention = convention;
        if constexpr (Kernel::derivative_order > 0)
            options.result_convention = libewald::MultipoleResultConvention::electric_field;
        const Bundle bundle(Kernel{Real(0.7), options});
        for (int sample = 0; sample < 4; ++sample)
        {
            typename Kernel::coordinate_type r;
            r(0)                 = Real(0.6 + sample * 0.3);
            r(1)                 = Real(-0.4 + sample * 0.1);
            r(2)                 = Real(0.8 - sample * 0.2);
            const auto reference = operator_reference(bundle, r, strided);
            const auto actual    = bundle.evaluate_real_space(r, strided);
            double     error = 0, norm = 0;
            for (std::size_t i = 0; i < actual.size; ++i)
            {
                REQUIRE(std::isfinite(actual.data()[i]));
                const double difference = double(actual.data()[i]) - double(reference.data()[i]);
                error += difference * difference;
                norm += double(reference.data()[i]) * double(reference.data()[i]);
            }
            const double tolerance = std::is_same_v<Real, float> ? 3e-5 : 2e-12;
            REQUIRE(std::sqrt(error / std::max(norm, 1e-300)) < tolerance);
        }
    }
}

template <std::size_t Rank, class Real>
void check_rank()
{
    check_fused_pair<libewald::CartesianMultipoleKernel<Rank, 0, Real>>();
    check_fused_pair<libewald::SymmetricMultipoleKernel<Rank, 0, Real>>();
    check_fused_pair<libewald::TesseralMultipoleKernel<Rank, 0, Real>>();
}

struct EmptyContext
{
};
struct Calls
{
    int prepare = 0, source = 0, operators = 0, contractions = 0;
};

// Synthetic non-multipole derivative provider: q*exp(x). Reciprocal/self/zero
// pieces are zero; only the real-space customization protocol is under test.
template <std::size_t Order, bool Shared, bool Fused>
struct ExponentialKernel
{
    using scalar_type                   = double;
    using coordinate_type               = libewald::Tensor<double, 3>;
    using source_type                   = libewald::Tensor<double>;
    using result_type                   = libewald::detail::CartesianTensor<Order, double>;
    using self_operator_type            = result_type;
    using zero_mode_context_type        = EmptyContext;
    using real_space_preparation_kernel = std::conditional_t<Shared, ExponentialKernel, void>;
    using real_space_contraction_kernel = std::conditional_t<Fused, ExponentialKernel, void>;
    template <std::size_t Additional>
    using spatial_derivative_kernel = ExponentialKernel<Order + Additional, Shared, Fused>;
    Calls* calls;
    auto   source_shape() const noexcept { return source_type::extents; }
    auto   result_shape() const noexcept { return result_type::extents; }
    bool   zero_mode_is_uniform() const noexcept { return true; }
    template <std::size_t Additional>
    auto spatial_derivative() const noexcept
    {
        return ExponentialKernel<Order + Additional, Shared, Fused>{calls};
    }
    template <std::size_t Additional>
    double prepare_real_space(const coordinate_type& r) const noexcept
    {
        ++calls->prepare;
        return std::exp(r(0));
    }
    template <class Source>
    double prepare_real_space_source(const Source& source) const noexcept
    {
        ++calls->source;
        return source();
    }
    result_type contract_real_space_prepared(double radial, double source) const noexcept
    {
        ++calls->contractions;
        result_type result;
        result.data()[0] = radial * source;
        return result;
    }
    template <class Source>
    result_type evaluate_real_space_prepared(double radial, const Source& source) const noexcept
    {
        return contract_real_space_prepared(radial, source());
    }
    template <class Source>
    result_type evaluate_real_space(const coordinate_type& r, const Source& source) const noexcept
    {
        return evaluate_real_space_prepared(prepare_real_space<0>(r), source);
    }
    auto prepare_reciprocal_space(const coordinate_type&) const noexcept
    {
        return libewald::DenseReciprocalOperator<result_type, result_type>{};
    }
    void self(libewald::detail::kernel_output_t<result_type> out) const noexcept
    {
        libewald::detail::write_kernel_output(out, result_type{});
    }
    void zero_mode(const zero_mode_context_type&,
                   const coordinate_type&,
                   libewald::detail::kernel_output_t<result_type> out) const noexcept
    {
        libewald::detail::write_kernel_output(out, result_type{});
    }
};

template <bool Shared, bool Fused>
void check_generic_bundle()
{
    Calls calls;
    using Kernel = ExponentialKernel<0, Shared, Fused>;
    const libewald::SpatialDerivativeBundle<Kernel, 2> bundle(Kernel{&calls});
    typename Kernel::coordinate_type                   r;
    r(0) = 0.3;
    typename Kernel::source_type source;
    source()          = 1.7;
    const auto actual = bundle.evaluate_real_space(r, source);
    REQUIRE(calls.prepare == (Shared ? 1 : 3));
    REQUIRE(calls.source == (Fused ? 1 : 0));
    REQUIRE(calls.operators == 0);
    REQUIRE(calls.contractions == 3);
    for (std::size_t i = 0; i < actual.size; ++i)
        REQUIRE(actual.data()[i] ==
                ((i == 0 || i == 1 || i == 4) ? std::exp(r(0)) * source() : 0.0));
}
}  // namespace

TEST_CASE("Fused multipole pairs preserve independent operator contractions",
          "[real_space][fusion]")
{
    []<std::size_t... Rank>(std::index_sequence<Rank...>)
    {
        (check_rank<Rank, double>(), ...);
        (check_rank<Rank, float>(), ...);
    }(std::make_index_sequence<6>{});
    check_fused_pair<libewald::CartesianMultipoleKernel<2, 1>, 3>();
    check_fused_pair<libewald::SymmetricMultipoleKernel<2, 1>, 3>();
    check_fused_pair<libewald::TesseralMultipoleKernel<2, 1>, 3>();
}

TEST_CASE("Non-multipole bundles independently opt into shared and fused evaluation",
          "[real_space][fusion]")
{
    check_generic_bundle<false, false>();
    check_generic_bundle<true, false>();
    check_generic_bundle<true, true>();
}

TEST_CASE("Derived kernels explicitly implement their pair law", "[real_space][fusion]")
{
    using Base = ExponentialKernel<0, true, true>;
    struct Direct : Base
    {
        result_type evaluate_real_space(const coordinate_type& r,
                                        const source_type&     source) const noexcept
        {
            return contract_real_space_prepared(prepare_real_space<0>(r), source());
        }
    };
    struct Modified : Direct
    {
        result_type evaluate_real_space(const coordinate_type&,
                                        const source_type& source) const noexcept
        {
            result_type result;
            result() = 42 * source();
            return result;
        }
    };
    static_assert(libewald::detail::DirectRealSpaceKernel<Direct, Base::source_type>);
    static_assert(libewald::detail::DirectRealSpaceKernel<Modified, Base::source_type>);
    Calls    calls;
    Modified modified;
    modified.calls = &calls;
    Base::coordinate_type r;
    Base::source_type     source;
    source()          = 2;
    const auto actual = modified.evaluate_real_space(r, source);
    REQUIRE(actual() == 84);
    REQUIRE(calls.prepare == 0);
}

TEST_CASE("Bundle evaluation preserves custom CPU pair exceptions", "[real_space][fusion]")
{
    using Base = ExponentialKernel<0, false, false>;
    struct Throwing : Base
    {
        result_type evaluate_real_space(const coordinate_type&, const source_type&) const
        {
            throw std::runtime_error("custom contraction");
        }
    };
    Calls    calls;
    Throwing kernel;
    kernel.calls = &calls;
    const libewald::SpatialDerivativeBundle<Throwing, 2> bundle(kernel);
    Base::coordinate_type                                r;
    Base::source_type                                    source;
    REQUIRE_THROWS_AS(bundle.evaluate_real_space(r, source), std::runtime_error);
}

TEST_CASE("Inherited preparation does not bypass a modified derivative provider",
          "[real_space][fusion]")
{
    using Base = ExponentialKernel<0, true, true>;
    struct Modified : Base
    {
        result_type evaluate_real_space(const coordinate_type&,
                                        const source_type& source) const noexcept
        {
            result_type result;
            result() = 42 * source();
            return result;
        }
    };
    Calls    calls;
    Modified kernel;
    kernel.calls = &calls;
    const libewald::SpatialDerivativeBundle<Modified, 2> bundle(kernel);
    Base::coordinate_type                                r;
    Base::source_type                                    source;
    source()          = 2;
    const auto actual = bundle.evaluate_real_space(r, source);
    REQUIRE(actual.data()[0] == 84);
    for (std::size_t i = 1; i < actual.size; ++i)
        REQUIRE(actual.data()[i] == ((i == 1 || i == 4) ? 2.0 : 0.0));
    REQUIRE(calls.source == 0);
}
