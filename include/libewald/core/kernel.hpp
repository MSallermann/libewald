#pragma once

/**
 * @file core/kernel.hpp
 * @brief Compile-time interface for user-defined Ewald kernels.
 */

#include <array>
#include <concepts>
#include <cstddef>
#include <libewald/core/tensor.hpp>
#include <ranges>
#include <type_traits>
#include <utility>

namespace libewald
{
/**
 * @brief Complex-valued reciprocal operator stored as two real values.
 * @tparam Operator Real tensor type used for each component.
 * @tparam HasRealPart Whether the real member may be nonzero.
 * @tparam HasImaginaryPart Whether the imaginary member may be nonzero.
 *
 * The represented operator is ``real + i * imaginary``. Keeping the two
 * components separate avoids ``std::complex`` storage and lets purely real
 * kernels use a real tensor directly.
 */
template <class Operator, bool HasRealPart = true, bool HasImaginaryPart = true>
struct SplitComplexOperator
{
    static_assert(HasRealPart || HasImaginaryPart,
                  "A split-complex operator must have at least one component");
    static constexpr bool has_real_part = HasRealPart;  ///< Real part may be nonzero.
    static constexpr bool has_imaginary_part =
        HasImaginaryPart;  ///< Imaginary part may be nonzero.

    Operator real;       ///< Real part of the reciprocal operator.
    Operator imaginary;  ///< Imaginary part of the reciprocal operator.
};

namespace detail
{
/** @brief Writable evaluation handle for caller-owned operator storage.
 * Tensor owners lend views; custom structured operators lend references. Split
 * operators preserve their compile-time active parts while borrowing each part.
 * This also works for DynamicTensor without requiring its definition here.
 */
template <class T, class = void>
struct KernelOutput
{
    using type = T&;
};
template <class T>
struct KernelOutput<T, std::void_t<decltype(std::declval<T&>().view())>>
{
    using type = decltype(std::declval<T&>().view());
};
template <class T, bool R, bool I>
struct KernelOutput<SplitComplexOperator<T, R, I>>
{
    using type = SplitComplexOperator<typename KernelOutput<T>::type, R, I>;
};
template <class T>
using kernel_output_t = typename KernelOutput<T>::type;

/// Borrow output storage without allocation or copying its values.
template <class T>
LIBEWALD_HOST_DEVICE constexpr kernel_output_t<T> kernel_output(T& value) noexcept
{
    if constexpr (requires { value.view(); })
        return value.view();
    else
        return value;
}
template <class T, bool R, bool I>
LIBEWALD_HOST_DEVICE constexpr kernel_output_t<SplitComplexOperator<T, R, I>> kernel_output(
    SplitComplexOperator<T, R, I>& value) noexcept
{
    return {kernel_output(value.real), kernel_output(value.imaginary)};
}

/// Copy a computed static value into a writable view, honoring output strides.
template <class T, std::size_t... E, class Value>
LIBEWALD_HOST_DEVICE constexpr void write_kernel_output(TensorView<T, E...> output,
                                                        const Value&        value) noexcept
{
    constexpr std::array<std::size_t, sizeof...(E)> shape{E...};
    for (std::size_t i = 0; i < output.size; ++i)
    {
        std::size_t    index  = i;
        std::ptrdiff_t offset = 0;
        for (std::size_t a = output.rank; a > 0; --a)
        {
            offset += static_cast<std::ptrdiff_t>(index % shape[a - 1]) * output.strides()[a - 1];
            index /= shape[a - 1];
        }
        output.data()[offset] = value.data()[i];
    }
}
/// Custom operator structures retain their existing assignment semantics.
template <class Output, class Value>
LIBEWALD_HOST_DEVICE constexpr void write_kernel_output(Output& output, const Value& value) noexcept
{
    output = value;
}
/// Copy only the active reciprocal parts; unused parts are never consumed.
template <class Output, class Value, bool R, bool I>
LIBEWALD_HOST_DEVICE constexpr void write_kernel_output(
    SplitComplexOperator<Output, R, I>&      output,
    const SplitComplexOperator<Value, R, I>& value) noexcept
{
    if constexpr (R) write_kernel_output(output.real, value.real);
    if constexpr (I) write_kernel_output(output.imaginary, value.imaginary);
}

/// Shape queries expose contiguous extent sequences, static arrays or runtime spans.
template <class Shape>
concept KernelShape =
    std::ranges::contiguous_range<Shape> &&
    std::same_as<std::remove_cv_t<std::ranges::range_value_t<Shape>>, std::size_t>;

/// @brief Scalar precision selected by a kernel's Cartesian coordinates.
template <class Kernel>
using kernel_scalar_t = typename Kernel::coordinate_type::value_type;

template <class T>
struct IsSplitComplexOperator : std::false_type
{
};

template <class Operator, bool HasRealPart, bool HasImaginaryPart>
struct IsSplitComplexOperator<SplitComplexOperator<Operator, HasRealPart, HasImaginaryPart>>
    : std::true_type
{
};

/// @brief Identify the split-real representation of a complex operator.
template <class T>
concept SplitComplexOperatorType = IsSplitComplexOperator<std::remove_cvref_t<T>>::value;

template <class T>
struct SplitComplexOperatorComponent;

template <class Operator, bool HasRealPart, bool HasImaginaryPart>
struct SplitComplexOperatorComponent<SplitComplexOperator<Operator, HasRealPart, HasImaginaryPart>>
{
    using type = Operator;
};

template <class T>
using split_complex_operator_component_t =
    typename SplitComplexOperatorComponent<std::remove_cvref_t<T>>::type;
}  // namespace detail

/**
 * @brief Analytical Ewald kernel writing into caller-owned storage.
 *
 * All four evaluation operations overwrite their supplied output and return void.
 * Evaluation is read-only, noexcept and allocation-free. The caller provides the
 * correct shape and memory space and keeps storage alive through queued work.
 * Source/result shapes come from the kernel instance: static kernels expose
 * constexpr arrays, runtime kernels expose runtime extent sequences. Algorithms
 * may impose further requirements on supported storage and execution backends.
 *
 * real_space(r, output), reciprocal_space(k, output) and self(output) produce
 * operators to contract with a source. zero_mode(context, position, output) produces the
 * already evaluated result. Reciprocal operators retain their real or split
 * representation, including compile-time knowledge of inactive complex parts.
 * Every zero mode accepts position. zero_mode_is_uniform() is an instance query:
 * true guarantees position independence for every valid context, including the
 * zero-mode strain response when supplied. Evaluators may then evaluate at the
 * origin once and broadcast. False allows per-target evaluation, even if a
 * particular context gives a uniform result. Strain hooks follow the same
 * output convention (see StrainKernel).
 *
 * detail::kernel_output(storage) borrows the appropriate handle: tensor views,
 * split views, or a reference to a custom structured operator. Returning owning
 * evaluation overloads are not part of this interface. Tensor allocation and
 * device transfers belong to preparation, never to per-pair/mode evaluation.
 *
 * The concept verifies signatures, not implementations or CUDA callability.
 * CUDA support must also be tested by instantiating the device evaluation path.
 */
template <class Kernel>
concept EwaldKernel =
    requires {
        typename Kernel::coordinate_type;
        typename Kernel::source_type;
        typename Kernel::result_type;
        typename Kernel::real_space_operator_type;
        typename Kernel::reciprocal_space_operator_type;
        typename Kernel::self_operator_type;
        typename Kernel::zero_mode_context_type;
    } &&
    requires(const Kernel&                                                            kernel,
             const typename Kernel::coordinate_type&                                  coordinate,
             const typename Kernel::zero_mode_context_type&                           context,
             detail::kernel_output_t<typename Kernel::real_space_operator_type>       real,
             detail::kernel_output_t<typename Kernel::reciprocal_space_operator_type> reciprocal,
             detail::kernel_output_t<typename Kernel::self_operator_type>             self,
             detail::kernel_output_t<typename Kernel::result_type>                    result) {
        { kernel.source_shape() } noexcept -> detail::KernelShape;
        { kernel.result_shape() } noexcept -> detail::KernelShape;
        { kernel.real_space(coordinate, real) } noexcept -> std::same_as<void>;
        { kernel.reciprocal_space(coordinate, reciprocal) } noexcept -> std::same_as<void>;
        { kernel.self(self) } noexcept -> std::same_as<void>;
        { kernel.zero_mode_is_uniform() } noexcept -> std::same_as<bool>;
        { kernel.zero_mode(context, coordinate, result) } noexcept -> std::same_as<void>;
    };

}  // namespace libewald
