#pragma once
#include <libewald/kernels/yukawa.hpp>

#include "kernel_value.hpp"

namespace test_support
{
// An internal two-component Yukawa interaction, deliberately unrelated to
// Cartesian multipoles. A packed radial operator exercises custom contraction.
template <class Real>
struct CoupledYukawa
{
    using coordinate_type = libewald::Tensor<Real, 3>;
    using source_type     = libewald::Tensor<Real, 2>;
    using result_type     = source_type;
    LIBEWALD_HOST_DEVICE constexpr bool zero_mode_is_uniform() const noexcept { return true; }

    constexpr auto source_shape() const noexcept { return source_type::extents; }
    constexpr auto result_shape() const noexcept { return result_type::extents; }

    struct Operator
    {
        Real radial;
    };
    using real_space_operator_type       = Operator;
    using reciprocal_space_operator_type = libewald::SplitComplexOperator<Operator>;
    using self_operator_type             = Operator;
    struct zero_mode_context_type
    {
        source_type total;
        Real        volume;
    };
    libewald::YukawaChargeKernel<Real> radial{Real{0.7}, Real{0.4}};

    LIBEWALD_HOST_DEVICE void real_space(const coordinate_type& r, Operator& output) const noexcept
    {
        output = {kernel_test::real_space(radial, r)()};
    }
    LIBEWALD_HOST_DEVICE void reciprocal_space(
        const coordinate_type&                                            k,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        const Real value = kernel_test::reciprocal_space(radial, k)();
        libewald::detail::write_kernel_output(
            output,
            reciprocal_space_operator_type{Operator{value}, Operator{Real{0.3} * k(0) * value}});
    }
    void self(Operator& output) const noexcept { output = {kernel_test::self(radial)()}; }
    LIBEWALD_HOST_DEVICE void zero_mode(
        const zero_mode_context_type&                  c,
        const coordinate_type&                         position,
        libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(
            output,
            contract(Operator{kernel_test::zero_mode(radial, {Real{1}, c.volume})()}, c.total));
    }

    template <class Source>
    LIBEWALD_HOST_DEVICE result_type contract(Operator op, const Source& source) const noexcept
    {
        result_type result;
        result(0) = op.radial * (Real{2} * source(0) + Real{0.4} * source(1));
        result(1) = op.radial * (Real{0.4} * source(0) + source(1));
        return result;
    }
};

}  // namespace test_support
