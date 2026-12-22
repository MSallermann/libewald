#pragma once
#include <libewald/core/kernel.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <libewald/kernels/yukawa.hpp>

#include "multipole_operator_reference.hpp"

namespace kernel_test
{
// Dense matrices are test diagnostics, not a kernel interface. Reconstruct them
// by applying unit sources, so component/formula tests cover the public API.
template <class Kernel, std::size_t... R, std::size_t... S>
auto operator_tensor(std::index_sequence<R...>, std::index_sequence<S...>)
    -> libewald::Tensor<typename Kernel::result_type::value_type,
                        Kernel::result_type::extents[R]...,
                        Kernel::source_type::extents[S]...>;
template <class Kernel>
using operator_t =
    decltype(operator_tensor<Kernel>(std::make_index_sequence<Kernel::result_type::rank>{},
                                     std::make_index_sequence<Kernel::source_type::rank>{}));

template <class Kernel, class Evaluate>
LIBEWALD_HOST_DEVICE auto matrix(const Kernel&, const Evaluate& evaluate)
{
    operator_t<Kernel> result;
    for (std::size_t j = 0; j < Kernel::source_type::size; ++j)
    {
        typename Kernel::source_type unit;
        unit.data()[j]   = 1;
        const auto value = evaluate(unit);
        for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
            result.data()[c * Kernel::source_type::size + j] = value.data()[c];
    }
    return result;
}

template <class Kernel>
LIBEWALD_HOST_DEVICE auto real_space(const Kernel&                           kernel,
                                     const typename Kernel::coordinate_type& r)
{
    return matrix(kernel,
                  [&](const auto& source) { return kernel.evaluate_real_space(r, source); });
}

// Independently materialize Cartesian derivatives for the fused-path oracle.
// This keeps the numerical reference separate from source contraction.
template <std::size_t M, std::size_t D, class Real>
LIBEWALD_HOST_DEVICE auto real_space(
    const libewald::CartesianMultipoleKernel<M, D, Real>&                           kernel,
    const typename libewald::CartesianMultipoleKernel<M, D, Real>::coordinate_type& r)
{
    const auto options = kernel.options();
    const Real sign =
        (options.source_convention == libewald::MultipoleKernelConvention::raw_derivative
             ? Real{1}
             : (M % 2 ? Real{-1} : Real{1})) *
        (options.result_convention == libewald::MultipoleResultConvention::electric_field
             ? Real{-1}
             : Real{1});
    return reference::short_range_cartesian_derivative<M + D>(
        libewald::kernels::prepare_short_range<M + D>(kernel.alpha(), r), sign);
}
template <std::size_t M, std::size_t D, class Real>
LIBEWALD_HOST_DEVICE auto real_space(
    const libewald::SymmetricMultipoleKernel<M, D, Real>&                           kernel,
    const typename libewald::SymmetricMultipoleKernel<M, D, Real>::coordinate_type& r)
{
    const auto options = kernel.options();
    const Real sign =
        (options.source_convention == libewald::MultipoleKernelConvention::raw_derivative
             ? Real{1}
             : (M % 2 ? Real{-1} : Real{1})) *
        (options.result_convention == libewald::MultipoleResultConvention::electric_field
             ? Real{-1}
             : Real{1});
    return reference::packed_short_range_operator<D, M>(
        libewald::kernels::prepare_short_range<M + D>(kernel.alpha(), r), sign);
}
template <std::size_t M, std::size_t D, class Real>
LIBEWALD_HOST_DEVICE auto real_space(
    const libewald::TesseralMultipoleKernel<M, D, Real>&                           kernel,
    const typename libewald::TesseralMultipoleKernel<M, D, Real>::coordinate_type& r)
{
    const auto options = kernel.options();
    const Real sign =
        (options.source_convention == libewald::MultipoleKernelConvention::raw_derivative
             ? Real{1}
             : (M % 2 ? Real{-1} : Real{1})) *
        (options.result_convention == libewald::MultipoleResultConvention::electric_field
             ? Real{-1}
             : Real{1});
    return reference::tesseral_short_range_operator<D, M>(
        libewald::kernels::prepare_short_range<M + D>(kernel.alpha(), r), sign);
}

template <class Kernel, class Operator, class Source>
LIBEWALD_HOST_DEVICE auto contract(const Kernel&, const Operator& op, const Source& source)
{
    auto                         coefficients = op;
    const auto                   value        = libewald::contract(coefficients, source);
    typename Kernel::result_type result;
    for (std::size_t c = 0; c < result.size; ++c) result.data()[c] = value.data()[c];
    return result;
}

// Explicit dense-reference arithmetic used to compare prepared maps.
template <class Kernel, class Operator, class Source>
auto apply_reference(const Kernel& kernel, const Operator& op, const Source& sr, const Source& si)
{
    libewald::SplitComplexOperator<typename Kernel::result_type> result;
    if constexpr (libewald::detail::SplitComplexOperatorType<Operator>)
    {
        if constexpr (Operator::has_real_part)
        {
            result.real      = kernel_test::contract(kernel, op.real, sr);
            result.imaginary = kernel_test::contract(kernel, op.real, si);
        }
        if constexpr (Operator::has_imaginary_part)
        {
            const auto ii = kernel_test::contract(kernel, op.imaginary, si);
            const auto ir = kernel_test::contract(kernel, op.imaginary, sr);
            for (std::size_t c = 0; c < result.real.size; ++c)
            {
                result.real.data()[c] -= ii.data()[c];
                result.imaginary.data()[c] += ir.data()[c];
            }
        }
    }
    else
    {
        result.real      = kernel_test::contract(kernel, op, sr);
        result.imaginary = kernel_test::contract(kernel, op, si);
    }
    return result;
}

template <class Kernel>
inline constexpr bool imaginary_reference = []
{
    if constexpr (requires { Kernel::multipole_order; })
        return (Kernel::multipole_order + Kernel::derivative_order) % 2 != 0;
    else if constexpr (requires { Kernel::complex_reference; })
        return Kernel::complex_reference;
    else
        return false;
}();
template <class Kernel>
using reciprocal_t =
    std::conditional_t<imaginary_reference<Kernel>,
                       libewald::SplitComplexOperator<operator_t<Kernel>, false, true>,
                       operator_t<Kernel>>;

template <class Kernel>
LIBEWALD_HOST_DEVICE auto reciprocal_space(const Kernel&                           kernel,
                                           const typename Kernel::coordinate_type& k)
{
    const auto map = kernel.prepare_reciprocal_space(k);
    if constexpr (imaginary_reference<Kernel>)
    {
        libewald::SplitComplexOperator<operator_t<Kernel>, false, true> result;
        result.imaginary =
            matrix(kernel,
                   [&](const auto& source)
                   { return map.apply(source, typename Kernel::source_type{}).imaginary; });
        return result;
    }
    else
        return matrix(kernel,
                      [&](const auto& source)
                      { return map.apply(source, typename Kernel::source_type{}).real; });
}
template <class Kernel>
LIBEWALD_HOST_DEVICE auto self(const Kernel& kernel)
{
    const auto map = kernel.prepare_self();
    return matrix(kernel, [&](const auto& source) { return map.apply(source); });
}
template <class Kernel>
LIBEWALD_HOST_DEVICE auto real_space_strain(const Kernel&                           kernel,
                                            const typename Kernel::coordinate_type& r,
                                            std::size_t                             a,
                                            std::size_t                             b)
{
    return matrix(kernel,
                  [&](const auto& source)
                  { return kernel.evaluate_real_space_strain(r, source, a, b); });
}
template <class Kernel>
LIBEWALD_HOST_DEVICE auto reciprocal_space_strain(const Kernel&                           kernel,
                                                  const typename Kernel::coordinate_type& k,
                                                  std::size_t                             a,
                                                  std::size_t                             b)
{
    const auto map = kernel.prepare_reciprocal_space_strain(k, a, b);
    if constexpr (imaginary_reference<Kernel>)
    {
        libewald::SplitComplexOperator<operator_t<Kernel>, false, true> result;
        result.imaginary =
            matrix(kernel,
                   [&](const auto& source)
                   { return map.apply(source, typename Kernel::source_type{}).imaginary; });
        return result;
    }
    else
        return matrix(kernel,
                      [&](const auto& source)
                      { return map.apply(source, typename Kernel::source_type{}).real; });
}
template <class Kernel>
LIBEWALD_HOST_DEVICE auto self_strain(const Kernel& kernel, std::size_t a, std::size_t b)
{
    const auto map = kernel.prepare_self_strain(a, b);
    return matrix(kernel, [&](const auto& source) { return map.apply(source); });
}
template <class Kernel>
LIBEWALD_HOST_DEVICE auto zero_mode(const Kernel&                                  kernel,
                                    const typename Kernel::zero_mode_context_type& context)
{
    typename Kernel::result_type result;
    kernel.zero_mode(
        context, typename Kernel::coordinate_type{}, libewald::detail::kernel_output(result));
    return result;
}
template <class Kernel>
LIBEWALD_HOST_DEVICE auto zero_mode(const Kernel&                                  kernel,
                                    const typename Kernel::zero_mode_context_type& context,
                                    const typename Kernel::coordinate_type&        position)
{
    typename Kernel::result_type result;
    kernel.zero_mode(context, position, libewald::detail::kernel_output(result));
    return result;
}
template <class Kernel>
LIBEWALD_HOST_DEVICE auto zero_mode_strain(const Kernel&                                  kernel,
                                           const typename Kernel::zero_mode_context_type& context,
                                           std::size_t                                    row,
                                           std::size_t                                    column)
{
    typename Kernel::result_type result;
    kernel.zero_mode_strain(context,
                            typename Kernel::coordinate_type{},
                            row,
                            column,
                            libewald::detail::kernel_output(result));
    return result;
}
template <class Kernel>
LIBEWALD_HOST_DEVICE auto zero_mode_strain(const Kernel&                                  kernel,
                                           const typename Kernel::zero_mode_context_type& context,
                                           const typename Kernel::coordinate_type&        position,
                                           std::size_t                                    row,
                                           std::size_t                                    column)
{
    typename Kernel::result_type result;
    kernel.zero_mode_strain(
        context, position, row, column, libewald::detail::kernel_output(result));
    return result;
}
}  // namespace kernel_test
