#pragma once
#include <libewald/kernels/yukawa.hpp>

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

    LIBEWALD_HOST_DEVICE Operator real_space(const coordinate_type& r) const noexcept
    {
        return {radial.real_space(r)()};
    }
    LIBEWALD_HOST_DEVICE reciprocal_space_operator_type
    reciprocal_space(const coordinate_type& k) const noexcept
    {
        const Real value = radial.reciprocal_space(k)();
        return {Operator{value}, Operator{Real{0.3} * k(0) * value}};
    }
    Operator    self() const noexcept { return {radial.self()()}; }
    result_type zero_mode(const zero_mode_context_type& c) const noexcept
    {
        return contract(Operator{radial.zero_mode({Real{1}, c.volume})()}, c.total);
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
