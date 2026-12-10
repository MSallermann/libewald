#pragma once

/**
 * @file core/kernel.hpp
 * @brief Compile-time interface for user-defined Ewald kernels.
 */

#include <concepts>
#include <type_traits>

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
 * kernels continue to return a real tensor directly.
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
 * @brief Requirements for an analytical kernel used by an Ewald summation.
 * @tparam Kernel User-defined kernel type.
 *
 * A kernel owns any parameters needed by its splitting, such as the Ewald
 * splitting parameter. Evaluations are read-only and return operator values:
 *
 * - ``real_space(displacement)`` returns the short-range operator in real space.
 * - ``reciprocal_space(wavevector)`` returns the long-range operator in
 *   reciprocal space. It may return a real tensor or ``SplitComplexOperator``.
 * - ``self()`` returns the long-range operator at zero displacement for the
 *   self-interaction correction.
 * - ``zero_mode(context)`` evaluates the reciprocal zero-mode contribution
 *   using any global information required by the kernel.
 *
 * The operator types describe mappings from ``source_type`` to ``result_type``.
 * Operators are applied through the generic tensor contraction by default.
 * A kernel may provide a ``contract(operator, source)`` member to customize
 * that application; see ``detail/kernel_contraction.hpp``. Each summation algorithm
 * adds the remaining requirements needed by its implementation. The zero mode
 * returns a fully evaluated ``result_type`` because it depends on global data
 * rather than on a single source value. For an integrable long-range kernel it
 * can be the ordinary finite term
 *
 * @f[
 *   \frac{1}{V}\widetilde T_\mathrm{lr}(0) : \sum_j s_j.
 * @f]
 *
 * Singular or conditionally convergent kernels can instead apply a
 * kernel-specific regularization or boundary convention. A kernel whose
 * Fourier transform vanishes at the origin returns zero. The zero mode is kept
 * separate from the nonzero reciprocal-vector loop in all three cases.
 *
 * Required nested types:
 *
 * - ``coordinate_type``: displacement and reciprocal-vector representation.
 * - ``source_type``: one source value, such as a charge or dipole.
 * - ``result_type``: one resulting field value.
 * - ``real_space_operator_type``: operator returned in real space.
 * - ``reciprocal_space_operator_type``: operator returned in reciprocal space.
 * - ``self_operator_type``: operator used for the self correction.
 * - ``zero_mode_context_type``: global data required to evaluate the zero mode.
 *
 * Evaluation functions must be callable on a const kernel, must not throw, and
 * must return their declared operator type by value.
 *
 * @par Example
 * @code{.cpp}
 * struct ScalarKernel {
 *     using coordinate_type = libewald::Tensor<double, 3>;
 *     using source_type = libewald::Tensor<double>;
 *     using result_type = libewald::Tensor<double>;
 *     using real_space_operator_type = libewald::Tensor<double>;
 *     using reciprocal_space_operator_type =
 *         libewald::SplitComplexOperator<libewald::Tensor<double>>;
 *     using self_operator_type = libewald::Tensor<double>;
 *     struct zero_mode_context_type {
 *         source_type total_source;
 *     };
 *
 *     real_space_operator_type real_space(
 *         const coordinate_type& displacement) const noexcept;
 *     reciprocal_space_operator_type reciprocal_space(
 *         const coordinate_type& wavevector) const noexcept;
 *     self_operator_type self() const noexcept;
 *     result_type zero_mode(
 *         const zero_mode_context_type& context) const noexcept;
 * };
 *
 * static_assert(libewald::EwaldKernel<ScalarKernel>);
 * @endcode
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
    requires(const Kernel& kernel, const typename Kernel::coordinate_type& coordinate) {
        {
            kernel.real_space(coordinate)
        } noexcept -> std::same_as<typename Kernel::real_space_operator_type>;
        {
            kernel.reciprocal_space(coordinate)
        } noexcept -> std::same_as<typename Kernel::reciprocal_space_operator_type>;
        { kernel.self() } noexcept -> std::same_as<typename Kernel::self_operator_type>;
    } &&
    requires(const Kernel&                                  kernel,
             const typename Kernel::zero_mode_context_type& zero_mode_context) {
        {
            kernel.zero_mode(zero_mode_context)
        } noexcept -> std::same_as<typename Kernel::result_type>;
    };

}  // namespace libewald
