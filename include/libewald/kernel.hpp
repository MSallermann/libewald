#pragma once

/**
 * @file kernel.hpp
 * @brief Compile-time interface for user-defined Ewald kernels.
 */

#include <concepts>

namespace libewald
{

/**
 * @brief Requirements for an analytical kernel used by an Ewald summation.
 * @tparam Kernel User-defined kernel type.
 *
 * A kernel owns any parameters needed by its splitting, such as the Ewald
 * splitting parameter. Evaluations are read-only and return operator values:
 *
 * - ``real_space(displacement)`` returns the short-range operator in real space.
 * - ``reciprocal_space(wavevector)`` returns the long-range operator in
 *   reciprocal space.
 * - ``self()`` returns the long-range operator at zero displacement for the
 *   self-interaction correction.
 * - ``zero_mode(context)`` evaluates the reciprocal zero-mode contribution
 *   using any global information required by the kernel.
 *
 * The operator types describe mappings from ``source_type`` to ``result_type``.
 * Their contraction remains outside this general concept; each summation
 * algorithm adds the requirements needed by its implementation. The zero mode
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
 *         libewald::Tensor<std::complex<double>>;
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
