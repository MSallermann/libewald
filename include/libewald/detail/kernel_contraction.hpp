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
/// @brief Marker for callers that have no prepared contraction layout.
struct NoPreparedContractionLayout
{
};

/** @brief Prepare offsets only for tensor operators.
 * Keeping the constrained layout construction in a function template also
 * avoids eager CUDA instantiation in the evaluator's nested dispatch lambdas.
 */
template <class Operator, class Source>
[[nodiscard]] auto optional_contraction_layout(const Operator& op, const Source& source)
{
    if constexpr (TensorArgument<Operator>)
        return make_contraction_layout(op, source);
    else
        return NoPreparedContractionLayout{};
}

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
 * @brief Check whether a kernel or the generic tensor path accepts prepared offsets.
 *
 * A custom kernel may provide ``contract(operator, source, layout)`` to reuse
 * layout information. Kernels with only the two-argument customization remain
 * valid and are selected as a fallback.
 */
template <class Kernel, class Operator, class Source, class Layout>
concept KernelOperatorContractibleWithLayout = requires(const Kernel&   kernel,
                                                        const Operator& tensor_operator,
                                                        const Source&   source,
                                                        const Layout&   layout) {
    {
        kernel.contract(tensor_operator, source, layout)
    } -> std::same_as<typename Kernel::result_type>;
} || requires(const Operator& tensor_operator, const Source& source, const Layout& layout) {
    { contract(tensor_operator, source, layout) } -> std::same_as<typename Kernel::result_type>;
} || KernelOperatorContractible<Kernel, Operator, Source>;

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

/**
 * @brief Apply an Ewald operator while reusing a prepared tensor layout.
 *
 * A three-argument kernel customization is preferred. A kernel that only
 * provides the ordinary two-argument customization keeps that behavior, while
 * kernels without a customization use the prepared generic tensor contraction.
 */
template <class Kernel, class Operator, class Source, class Layout>
    requires KernelOperatorContractibleWithLayout<Kernel, Operator, Source, Layout>
[[nodiscard]] LIBEWALD_HOST_DEVICE auto contract_with_kernel(const Kernel&   kernel,
                                                             const Operator& operator_value,
                                                             const Source&   source,
                                                             const Layout&   layout) ->
    typename Kernel::result_type
{
    if constexpr (requires {
                      {
                          kernel.contract(operator_value, source, layout)
                      } -> std::same_as<typename Kernel::result_type>;
                  })
    {
        return kernel.contract(operator_value, source, layout);
    }
    else if constexpr (requires {
                           {
                               kernel.contract(operator_value, source)
                           } -> std::same_as<typename Kernel::result_type>;
                       })
    {
        return kernel.contract(operator_value, source);
    }
    else
    {
        return contract(operator_value, source, layout);
    }
}
/** @brief Explicit opt-in for evaluating a pair without materializing its operator.
 * Inherited hooks are deliberately ignored unless the derived kernel opts in
 * again: its real_space() or contract() may implement a different pair law.
 */
template <class Kernel, class Source>
concept DirectRealSpaceKernel = requires(const Kernel&                           kernel,
                                         const typename Kernel::coordinate_type& displacement,
                                         const Source&                           source) {
    requires std::same_as<Kernel, typename Kernel::real_space_evaluation_kernel>;
    {
        kernel.evaluate_real_space(displacement, source)
    } -> std::same_as<typename Kernel::result_type>;
};

/// Dispatch pair evaluation, preserving custom contractions and strided layouts.
template <class Kernel, class Source, class Layout = NoPreparedContractionLayout>
[[nodiscard]] LIBEWALD_HOST_DEVICE auto evaluate_real_space_with_kernel(
    const Kernel&                           kernel,
    const typename Kernel::coordinate_type& displacement,
    const Source&                           source,
    const Layout&                           layout = {}) -> typename Kernel::result_type
{
    if constexpr (DirectRealSpaceKernel<Kernel, Source>)
    {
        return kernel.evaluate_real_space(displacement, source);
    }
    else
    {
        typename Kernel::real_space_operator_type op;
        kernel.real_space(displacement, kernel_output(op));
        if constexpr (std::same_as<Layout, NoPreparedContractionLayout>)
            return contract_with_kernel(kernel, op, source);
        else
            return contract_with_kernel(kernel, op, source, layout);
    }
}

}  // namespace detail
}  // namespace libewald
