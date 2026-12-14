#pragma once
#include <libewald/core/reciprocal_operator.hpp>
#include <libewald/kernels/yukawa.hpp>

#include "kernel_value.hpp"

namespace test_support
{
// An internal two-component Yukawa interaction, deliberately unrelated to
// Cartesian multipoles. Pair/Fourier evaluation exposes no operator-building API.
template <class Real>
struct CoupledYukawa
{
    using coordinate_type = libewald::Tensor<Real, 3>;
    using source_type     = libewald::Tensor<Real, 2>;
    using result_type     = source_type;
    LIBEWALD_HOST_DEVICE constexpr bool zero_mode_is_uniform() const noexcept { return true; }

    constexpr auto source_shape() const noexcept { return source_type::extents; }
    constexpr auto result_shape() const noexcept { return result_type::extents; }

    struct zero_mode_context_type
    {
        source_type total;
        Real        volume;
    };
    libewald::YukawaChargeKernel<Real> radial{Real{0.7}, Real{0.4}};

    template <class Source>
    LIBEWALD_HOST_DEVICE result_type evaluate_real_space(const coordinate_type& r,
                                                         const Source&          source) const
    {
        libewald::Tensor<Real> unit;
        unit() = Real{1};
        return apply_coupling(radial.evaluate_real_space(r, unit)(), source);
    }

    // This two-channel Fourier map has rank two, so no rank-one factorization
    // can represent it. Its prepared state deliberately has no default constructor.
    struct PreparedReciprocal
    {
        libewald::DenseReciprocalOperator<result_type, libewald::Tensor<Real, 2, 2>> map;
        LIBEWALD_HOST_DEVICE explicit PreparedReciprocal(Real value, Real phase)
        {
            map.real(0, 0) = Real{2} * value;
            map.real(0, 1) = map.real(1, 0) = Real{0.4} * value;
            map.real(1, 1)                  = value;
            for (std::size_t c = 0; c < 4; ++c)
                map.imaginary.data()[c] = phase * map.real.data()[c];
        }
        template <class Source>
        LIBEWALD_HOST_DEVICE auto apply(const Source& sr, const Source& si) const
        {
            return map.apply(sr, si);
        }
    };
    LIBEWALD_HOST_DEVICE auto prepare_reciprocal_space(const coordinate_type& k) const
    {
        return PreparedReciprocal(radial.prepare_reciprocal_space(k).real(), Real{0.3} * k(0));
    }
    auto prepare_self() const noexcept
    {
        libewald::DenseOperator<result_type, libewald::Tensor<Real, 2, 2>> result;
        const auto factor         = radial.prepare_self().coefficients();
        result.coefficients(0, 0) = Real{2} * factor;
        result.coefficients(0, 1) = result.coefficients(1, 0) = Real{0.4} * factor;
        result.coefficients(1, 1)                             = factor;
        return result;
    }
    LIBEWALD_HOST_DEVICE void zero_mode(
        const zero_mode_context_type&                  c,
        const coordinate_type&                         position,
        libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(
            output, apply_coupling(kernel_test::zero_mode(radial, {Real{1}, c.volume})(), c.total));
    }

    template <class Source>
    LIBEWALD_HOST_DEVICE result_type apply_coupling(Real          factor,
                                                    const Source& source) const noexcept
    {
        result_type result;
        result(0) = factor * (Real{2} * source(0) + Real{0.4} * source(1));
        result(1) = factor * (Real{0.4} * source(0) + source(1));
        return result;
    }
};

}  // namespace test_support
