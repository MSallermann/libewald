#pragma once
#include <libewald/ewald/summation/reciprocal_space.hpp>
namespace kernel_test
{
template <class Kernel>
struct PreparedOperatorReference
{
    Kernel                                          kernel;
    typename Kernel::reciprocal_space_operator_type op;
    template <class Source>
    LIBEWALD_HOST_DEVICE auto apply(const Source& sr, const Source& si) const
    {
        return libewald::detail::apply_reciprocal_operator(kernel, op, sr, si);
    }
};
template <class Kernel>
LIBEWALD_HOST_DEVICE auto prepare_operator_reference(const Kernel&                           kernel,
                                                     const typename Kernel::coordinate_type& k)
{
    PreparedOperatorReference<Kernel> prepared{kernel, {}};
    kernel.reciprocal_space(k, libewald::detail::kernel_output(prepared.op));
    return prepared;
}
}  // namespace kernel_test
