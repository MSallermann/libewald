#pragma once
#include <libewald/core/kernel.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/yukawa.hpp>

namespace kernel_test
{
// Test-only value adapters: allocate static storage and exercise the output API.
// Scalar radial references are the potential of a unit charge.
template <class Real>
LIBEWALD_HOST_DEVICE auto real_space(
    const libewald::CoulombPotentialKernel<Real>&                           kernel,
    const typename libewald::CoulombPotentialKernel<Real>::coordinate_type& coordinate)
{
    typename libewald::CoulombPotentialKernel<Real>::source_type source;
    source() = Real{1};
    return kernel.evaluate_real_space(coordinate, source);
}
template <class Real>
LIBEWALD_HOST_DEVICE auto real_space(
    const libewald::YukawaChargeKernel<Real>&                           kernel,
    const typename libewald::YukawaChargeKernel<Real>::coordinate_type& coordinate)
{
    typename libewald::YukawaChargeKernel<Real>::source_type source;
    source() = Real{1};
    return kernel.evaluate_real_space(coordinate, source);
}
template <class Kernel>
LIBEWALD_HOST_DEVICE auto real_space(const Kernel&                           kernel,
                                     const typename Kernel::coordinate_type& coordinate)
{
    typename Kernel::real_space_operator_type result;
    kernel.real_space(coordinate, libewald::detail::kernel_output(result));
    return result;
}
template <class Kernel>
LIBEWALD_HOST_DEVICE auto reciprocal_space(const Kernel&                           kernel,
                                           const typename Kernel::coordinate_type& coordinate)
{
    typename Kernel::reciprocal_space_operator_type result;
    kernel.reciprocal_space(coordinate, libewald::detail::kernel_output(result));
    return result;
}
template <class Kernel>
LIBEWALD_HOST_DEVICE auto self(const Kernel& kernel)
{
    typename Kernel::self_operator_type result;
    kernel.self(libewald::detail::kernel_output(result));
    return result;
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
LIBEWALD_HOST_DEVICE auto real_space_strain(const Kernel&                           kernel,
                                            const typename Kernel::coordinate_type& coordinate,
                                            std::size_t                             row,
                                            std::size_t                             column)
{
    typename Kernel::real_space_operator_type result;
    kernel.real_space_strain(coordinate, row, column, libewald::detail::kernel_output(result));
    return result;
}
template <class Kernel>
LIBEWALD_HOST_DEVICE auto reciprocal_space_strain(
    const Kernel&                           kernel,
    const typename Kernel::coordinate_type& coordinate,
    std::size_t                             row,
    std::size_t                             column)
{
    typename Kernel::reciprocal_space_operator_type result;
    kernel.reciprocal_space_strain(
        coordinate, row, column, libewald::detail::kernel_output(result));
    return result;
}
template <class Kernel>
LIBEWALD_HOST_DEVICE auto self_strain(const Kernel& kernel, std::size_t row, std::size_t column)
{
    typename Kernel::self_operator_type result;
    kernel.self_strain(row, column, libewald::detail::kernel_output(result));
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
