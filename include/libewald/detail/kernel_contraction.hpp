#pragma once

/**
 * @file detail/kernel_contraction.hpp
 * @brief Customizable application of Ewald operators to source values.
 */

#include <concepts>
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor_contraction.hpp>

namespace libewald
{
namespace detail
{
/**
 * @brief Check whether a kernel can apply an operator to a source value.
 *
 * A kernel may provide a member ``contract(operator, source)`` when its
 * operator representation is not a plain tensor, or when a specialized
 * contraction is useful for performance. If it does not, the ordinary
 * ``libewald::contract`` tensor contraction is used as the fallback.
 */
template <class Kernel, class Operator, class Source>
concept KernelOperatorContractible =
    requires(const Kernel& kernel, const Operator& tensor_operator, const Source& source) {
        { kernel.contract(tensor_operator, source) } -> std::same_as<typename Kernel::result_type>;
    } || requires(const Operator& tensor_operator, const Source& source) {
        { contract(tensor_operator, source) } -> std::same_as<typename Kernel::result_type>;
    };

/**
 * @brief Apply an Ewald operator using a kernel customization when available.
 *
 * The member customization is selected first. This makes it possible for a
 * kernel to use a packed, sparse, or otherwise non-tensor operator while
 * retaining the existing tensor contraction for ordinary kernels.
 */
template <class Kernel, class Operator, class Source>
    requires KernelOperatorContractible<Kernel, Operator, Source>
[[nodiscard]] LIBEWALD_HOST_DEVICE auto contract_with_kernel(const Kernel&   kernel,
                                                             const Operator& operator_value,
                                                             const Source&   source) ->
    typename Kernel::result_type
{
    if constexpr (requires {
                      {
                          kernel.contract(operator_value, source)
                      } -> std::same_as<typename Kernel::result_type>;
                  })
    {
        return kernel.contract(operator_value, source);
    }
    else
    {
        return contract(operator_value, source);
    }
}
}  // namespace detail
}  // namespace libewald
