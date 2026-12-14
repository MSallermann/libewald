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
/** @brief Writable field storage for zero-mode evaluation.
 * Tensor owners lend views; custom field values lend references.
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
/// Custom field structures retain their assignment semantics.
template <class Output, class Value>
LIBEWALD_HOST_DEVICE constexpr void write_kernel_output(Output& output, const Value& value) noexcept
{
    output = value;
}
/// Shape queries expose contiguous extent sequences, static arrays or runtime spans.
template <class Shape>
concept KernelShape =
    std::ranges::contiguous_range<Shape> &&
    std::same_as<std::remove_cv_t<std::ranges::range_value_t<Shape>>, std::size_t>;

/// @brief Scalar precision selected by a kernel's Cartesian coordinates.
template <class Kernel>
using kernel_scalar_t = typename Kernel::coordinate_type::value_type;

/// Representation selected by a kernel for its prepared Fourier-space map.
template <class Kernel>
using prepared_reciprocal_operator_t =
    decltype(std::declval<const Kernel&>().prepare_reciprocal_space(
        std::declval<const typename Kernel::coordinate_type&>()));

/// A prepared real map applies without access to the originating kernel.
template <class Operator, class Source, class Result>
concept PreparedOperator = requires(const Operator& op, const Source& source) {
    { op.apply(source) } -> std::same_as<Result>;
};

template <class Kernel>
using prepared_self_operator_t = decltype(std::declval<const Kernel&>().prepare_self());

/// The stored map must apply through a const reference, including after upload.
template <class Operator, class Source, class Result>
concept PreparedReciprocalOperator =
    requires(const Operator& op, const Source& sr, const Source& si) {
        { op.apply(sr, si) } -> std::same_as<SplitComplexOperator<Result>>;
    };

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

}  // namespace detail

/**
 * @brief Ewald kernel with direct pair evaluation and a prepared Fourier map.
 *
 * evaluate_real_space(r, source) returns the contracted pair field. A prepared
 * reciprocal map applies to the real and imaginary parts of a Fourier source
 * and returns SplitComplexOperator<result_type>. Its representation is owned
 * by the kernel: dense, separable, or another application-specific form.
 * Neither operation requires a materialized real-space or reciprocal tensor.
 *
 * prepare_self() supplies a position-independent map with apply(source); zero_mode
 * writes the evaluated field. Shapes and uniformity are instance queries.
 * Host pair evaluation may throw; device operations must not throw. Per-pair
 * evaluation and prepared-map application must be allocation-free on CUDA.
 * This concept checks signatures, not mathematical correctness or CUDA support.
 */
template <class Kernel>
concept EwaldKernel =
    requires {
        typename Kernel::coordinate_type;
        typename Kernel::source_type;
        typename Kernel::result_type;
        typename Kernel::zero_mode_context_type;
    } && requires(const Kernel&                                         kernel,
                  const typename Kernel::coordinate_type&               coordinate,
                  const typename Kernel::zero_mode_context_type&        context,
                  const typename Kernel::source_type&                   source,
                  detail::kernel_output_t<typename Kernel::result_type> result) {
        { kernel.source_shape() } noexcept -> detail::KernelShape;
        { kernel.result_shape() } noexcept -> detail::KernelShape;
        {
            kernel.evaluate_real_space(coordinate, source)
        } -> std::same_as<typename Kernel::result_type>;
        requires detail::PreparedReciprocalOperator<detail::prepared_reciprocal_operator_t<Kernel>,
                                                    typename Kernel::source_type,
                                                    typename Kernel::result_type>;
        { kernel.prepare_self() } noexcept;
        requires detail::PreparedOperator<detail::prepared_self_operator_t<Kernel>,
                                          typename Kernel::source_type,
                                          typename Kernel::result_type>;
        { kernel.zero_mode_is_uniform() } noexcept -> std::same_as<bool>;
        { kernel.zero_mode(context, coordinate, result) } noexcept -> std::same_as<void>;
    };

}  // namespace libewald
