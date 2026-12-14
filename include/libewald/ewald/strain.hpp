#pragma once

/**
 * @file ewald/strain.hpp
 * @brief Evaluate how a field changes when the periodic cell is deformed.
 *
 * A deformation moves the cell vectors and particle positions together:
 * @f$ A'=(I+\epsilon)A @f$ and @f$ r_i'=(I+\epsilon)r_i @f$.
 * Here A has the cell vectors as columns. Fractional particle positions,
 * Cartesian source components, and kernel parameters stay fixed. For example,
 * epsilon_xy shifts the x coordinate by epsilon_xy times the y coordinate.
 *
 * StrainDerivativeKernel collects the nine derivatives of a kernel's field
 * with respect to epsilon. It uses analytic formulas supplied by the kernel;
 * it does not perturb the cell numerically or derive those formulas itself.
 * The result is a field response, not an energy derivative or a virial. The
 * application must supply its energy contraction and any response of moments
 * or other quantities that are not held fixed in its physical deformation.
 */

#include <array>
#include <concepts>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor.hpp>
#include <libewald/detail/kernel_contraction.hpp>
#include <libewald/ewald/summation/reciprocal_space.hpp>
#include <utility>

namespace libewald
{
/**
 * @brief Check that a kernel supplies every contribution to a cell derivative.
 * @tparam Kernel Base Ewald kernel whose field is to be differentiated.
 *
 * Derivatives are with respect to epsilon_ab in A' = (I + epsilon) A, at
 * fixed fractional particle positions, Cartesian sources, and kernel parameters.
 * All nine components are independent; epsilon need not be symmetric.
 * Reciprocal hooks include the derivative of 1/V, but leave the ordinary
 * outer 1/V factor to the evaluator. Zero-mode hooks differentiate both the
 * field and the cell-dependent global quantities in their context.
 *
 * Each hook takes zero-based Cartesian row a and column b (x=0, y=1, z=2):
 * - real_space_strain(r, a, b, output) writes the operator response to epsilon_ab.
 *   If cell dependence enters only through r, this is r_b times dK/dr_a.
 * - reciprocal_space_strain(k, a, b, output) writes
 *   @f$-\delta_{ab}K-k_a\partial K/\partial k_b@f$ when the only dependence
 *   is through k and volume. The first term accounts for the change in 1/V.
 * - self_strain(a, b, output) differentiates the self operator with its existing sign convention.
 * - zero_mode_strain(context, position, a, b, output) writes the complete zero-mode field
 *   response, already including its volume dependence and context response.
 *
 * The first three hooks write operators to contract with sources; the last
 * writes field values. All hooks must be noexcept and return void. Output
 * storage is supplied by the caller, as in EwaldKernel. This concept checks those signatures, not
 * the mathematics.
 */
template <class Kernel>
concept StrainKernel =
    EwaldKernel<Kernel> &&
    requires(const Kernel&                                                            kernel,
             const typename Kernel::coordinate_type&                                  coordinate,
             const typename Kernel::zero_mode_context_type&                           context,
             std::size_t                                                              a,
             std::size_t                                                              b,
             detail::kernel_output_t<typename Kernel::real_space_operator_type>       real,
             detail::kernel_output_t<typename Kernel::reciprocal_space_operator_type> reciprocal,
             detail::kernel_output_t<typename Kernel::self_operator_type>             self,
             detail::kernel_output_t<typename Kernel::result_type>                    result) {
        { kernel.real_space_strain(coordinate, a, b, real) } noexcept -> std::same_as<void>;
        {
            kernel.reciprocal_space_strain(coordinate, a, b, reciprocal)
        } noexcept -> std::same_as<void>;
        { kernel.self_strain(a, b, self) } noexcept -> std::same_as<void>;
        {
            kernel.zero_mode_strain(context, coordinate, a, b, result)
        } noexcept -> std::same_as<void>;
    };

namespace detail
{
/** @brief Describe a field tensor with two extra deformation axes.
 * @tparam TensorType Base field tensor type.
 * @tparam Axes All base axis indices, carried by the unnamed compile-time list.
 *
 * The described shape is (base extents..., 3, 3). The function has no body:
 * decltype uses its return type without calling it. This preserves even a
 * packed field's storage shape while adding separate deformation indices.
 */
template <class TensorType, std::size_t... Axes>
auto strain_result(std::index_sequence<Axes...>)
    -> Tensor<typename TensorType::value_type, TensorType::extents[Axes]..., 3, 3>;

/// Base field tensor type with trailing row/column axes for epsilon_ab.
template <class TensorType>
using strain_result_t =
    decltype(strain_result<TensorType>(std::make_index_sequence<TensorType::rank>{}));

/** @brief Store one base-format operator for each of the nine deformations.
 * @tparam Operator The base kernel's operator type, including packed/custom types.
 *
 * components[3*a+b] represents the response to epsilon_ab. Keeping the operators
 * separate lets the base kernel contract its source axes as usual. Only after
 * contraction are deformation axes appended to the field result; they must not
 * be mistaken for additional source indices.
 */
template <class Operator>
struct StrainOperators
{
    std::array<Operator, 9> components;  ///< Row-major order: xx, xy, xz, yx, ..., zz.
};

/** @brief Select storage for nine Fourier-operator responses.
 * @tparam Operator Base reciprocal operator type.
 *
 * An ordinary real operator uses one StrainOperators collection. The split
 * complex specialization stores the real and imaginary collections separately
 * so the evaluator can keep using its normal complex-operator handling.
 */
template <class Operator>
struct StrainReciprocalOperator
{
    using type = StrainOperators<Operator>;
};

/** @brief Preserve which complex parts exist when adding deformation axes.
 * @tparam Operator Type of one real-valued Fourier operator component.
 * @tparam Real Whether the base operator has a real part.
 * @tparam Imaginary Whether the base operator has an imaginary part.
 *
 * Missing parts remain absent; this wrapper does not create nine full complex
 * operators when the base kernel needs only one of the two parts.
 */
template <class Operator, bool Real, bool Imaginary>
struct StrainReciprocalOperator<SplitComplexOperator<Operator, Real, Imaginary>>
{
    using type = SplitComplexOperator<StrainOperators<Operator>, Real, Imaginary>;
};
}  // namespace detail

/**
 * @brief An Ewald kernel returning the wrapped field's cell-deformation derivative.
 * @tparam Kernel Kernel satisfying StrainKernel; no energy or multipole traits needed.
 *
 * If the base field has shape (d0, ...), the result has shape (d0, ..., 3, 3).
 * A packed symmetric field retains its packed axis: shape (components, 3, 3).
 * Deformation axes remain independent of the symmetric field indices.
 * For a vector field, result(c, a, b) means dF_c/d epsilon_ab. With scalar
 * potential energy U = (1/2) sum_p q_p phi_p and fixed charges, the convention
 * W_ab = -dU/d epsilon_ba gives
 * @f$ W_{ab}=-\tfrac12\sum_p q_p D_p(b,a) @f$.
 * Other energy couplings require their own signs, factors, and chain rules.
 * In particular, this adapter supplies no minus sign or pair-counting factor.
 *
 * All nine deformation entries are retained, even for symmetric fields. A
 * symmetric strain response can be formed by symmetrizing the last two axes;
 * the adapter does not assume that antisymmetric responses vanish.
 * Sources and zero-mode context retain their base types. The adapter owns a
 * copy of the kernel and applies its contraction to each strain operator.
 *
 * Wrap the adapter in a FieldKernel and pass it to PreparedPlan, just like any
 * other output field.
 * A PreparedPlan containing both kernel and StrainDerivativeKernel{kernel}
 * shares source assignment and forward FFTs and batches the inverse transforms.
 * Workspaces are prepared once; evaluation adds no dynamic allocation.
 *
 * @code{.cpp}
 * const auto derivative = libewald::StrainDerivativeKernel{kernel};
 * std::vector<libewald::FieldKernel<>> kernels{derivative};
 * libewald::PreparedPlan plan(cell, cutoffs, kernels, executor);
 * // result(i, ..., a, b) = d field(i, ...) / d epsilon_ab
 * @endcode
 */
template <StrainKernel Kernel>
class StrainDerivativeKernel
{
   public:
    /// @brief Wrapped kernel type.
    using base_kernel_type = Kernel;
    /// @brief Cartesian displacement or wavevector, unchanged from the base kernel.
    using coordinate_type = typename Kernel::coordinate_type;
    /// @brief Source tensor, unchanged from the base kernel.
    using source_type = typename Kernel::source_type;
    /// @brief Base field tensor with two trailing deformation axes.
    using result_type = detail::strain_result_t<typename Kernel::result_type>;
    /// @brief Nine short-range operators in the base representation.
    using real_space_operator_type =
        detail::StrainOperators<typename Kernel::real_space_operator_type>;
    /// @brief Nine Fourier operators, preserving the base split-complex convention.
    using reciprocal_space_operator_type = typename detail::StrainReciprocalOperator<
        typename Kernel::reciprocal_space_operator_type>::type;
    /// @brief Nine derivatives of the self operator.
    using self_operator_type = detail::StrainOperators<typename Kernel::self_operator_type>;
    /// @brief Base context, including any global data needed for its cell derivative.
    using zero_mode_context_type = typename Kernel::zero_mode_context_type;

    /** @brief Store the kernel whose analytic derivatives define the response.
     * @param kernel Base kernel, including its current numerical parameters.
     *        Passed by value and moved into the adapter.
     */
    LIBEWALD_HOST_DEVICE explicit StrainDerivativeKernel(Kernel kernel) : kernel_(std::move(kernel))
    {
    }

    /** @brief Inspect the stored base kernel without copying it.
     * @return Const reference valid for the lifetime of this adapter. Evaluators
     *         can also use it to access specialized global contractions.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE const Kernel& kernel() const noexcept { return kernel_; }

    template <class Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type evaluate_real_space(const coordinate_type& r,
                                                                       const Source& source) const
    {
        result_type result{};
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b)
            {
                typename Kernel::real_space_operator_type op;
                kernel_.real_space_strain(r, a, b, detail::kernel_output(op));
                const auto value = detail::contract_with_kernel(kernel_, op, source);
                for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                    result.data()[c * 9 + a * 3 + b] = value.data()[c];
            }
        return result;
    }

    struct PreparedReciprocal
    {
        Kernel                         kernel;
        reciprocal_space_operator_type op;
        template <class Source>
        [[nodiscard]] LIBEWALD_HOST_DEVICE auto apply(const Source& sr, const Source& si) const
        {
            return detail::apply_reciprocal_operator(StrainDerivativeKernel(kernel), op, sr, si);
        }
    };

    [[nodiscard]] LIBEWALD_HOST_DEVICE PreparedReciprocal
    prepare_reciprocal_space(const coordinate_type& k) const
    {
        PreparedReciprocal prepared{kernel_, {}};
        reciprocal_space(k, detail::kernel_output(prepared.op));
        return prepared;
    }

    /** @brief Build the nine real-space operator derivatives for one pair image.
     * @param r Source-to-target displacement including the periodic translation,
     *        subject to the base kernel's valid-displacement requirements.
     * @param output Destination for operators indexed by components[3*a+b] for epsilon_ab. No
     * source has been contracted and no other pairs have been summed.
     *
     * Moving the cell and positions changes r_a by epsilon_ab*r_b, which gives
     * r_b*dK/dr_a. Each base hook supplies that derivative and any additional
     * explicit cell dependence; this method only collects the nine responses.
     */
    LIBEWALD_HOST_DEVICE void real_space(
        const coordinate_type&                                      r,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        real_space_operator_type result;
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b)
                kernel_.real_space_strain(
                    r, a, b, detail::kernel_output(result.components[3 * a + b]));
        libewald::detail::write_kernel_output(output, result);
    }

    /** @brief Build the nine reciprocal operator derivatives for one mode.
     * @param k Nonzero Cartesian reciprocal vector of the current cell.
     * @param output Destination for operator responses with the base real/imaginary representation
     *         retained. The usual evaluator still supplies the outer 1/V factor.
     *
     * Under deformation, k becomes (I+epsilon)^(-T)*k. Differentiating both k
     * and 1/V gives -delta_ab*K-k_a*dK/dk_b inside that factor. The base hook
     * supplies this expression and any explicit response of its operator.
     * This method neither runs FFTs nor contracts sources. The zero mode must
     * be obtained separately through zero_mode(), not by passing k=0 here.
     */
    LIBEWALD_HOST_DEVICE void reciprocal_space(
        const coordinate_type&                                            k,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        reciprocal_space_operator_type result;
        for (std::size_t a = 0; a < 3; ++a)
        {
            for (std::size_t b = 0; b < 3; ++b)
            {
                typename Kernel::reciprocal_space_operator_type op;
                kernel_.reciprocal_space_strain(k, a, b, detail::kernel_output(op));
                if constexpr (detail::SplitComplexOperatorType<reciprocal_space_operator_type>)
                {
                    if constexpr (reciprocal_space_operator_type::has_real_part)
                        result.real.components[3 * a + b] = op.real;
                    if constexpr (reciprocal_space_operator_type::has_imaginary_part)
                        result.imaginary.components[3 * a + b] = op.imaginary;
                }
                else
                    result.components[3 * a + b] = op;
            }
        }
        libewald::detail::write_kernel_output(output, result);
    }

    /** @brief Collect derivatives of the base kernel's self operator.
     * @param output Destination for nine operators in components[3*a+b] order, to contract with the
     *         corresponding particle's source. The evaluator handles the self
     *         correction using the same convention as for the base kernel.
     *
     * The derivative is often zero at fixed kernel parameters, but the wrapper
     * calls each hook rather than assuming this for all kernels.
     */
    LIBEWALD_HOST_DEVICE void self(
        libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        self_operator_type result;
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b)
                kernel_.self_strain(a, b, detail::kernel_output(result.components[3 * a + b]));
        libewald::detail::write_kernel_output(output, result);
    }

    /** @brief Boundary strain including deformation of the target position.
     *
     * The base kernel supplies the derivative of the complete boundary result,
     * including changes of volume, global moments, and target position under
     * its strain convention. No additional source contraction is applied.
     * @param context Global source and boundary data required by the base kernel.
     * @param position Cartesian target position.
     * @param output Destination for the complete packed boundary response.
     */
    LIBEWALD_HOST_DEVICE void zero_mode(
        const zero_mode_context_type&                  context,
        const coordinate_type&                         position,
        libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        result_type result;
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b)
            {
                typename Kernel::result_type value;
                kernel_.zero_mode_strain(context, position, a, b, detail::kernel_output(value));
                for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                    result.data()[c * 9 + 3 * a + b] = value.data()[c];
            }
        libewald::detail::write_kernel_output(output, result);
        return;
    }

    /** @brief Apply each deformation operator to a source and collect the fields.
     * @tparam Operator Type of one base operator, not the nine-operator wrapper.
     * @tparam Source Tensor or compatible view accepted by the base contraction.
     * @param op Nine real-space or self operators, or one real-valued part of
     *        the reciprocal response. Complex parts are handled by the evaluator.
     * @param source Source values in the base kernel's shape and representation.
     * @return Field response with deformation axes last; the flat index is
     *         field_component*9 + 3*a+b for the epsilon_ab derivative.
     *
     * Delegating each contraction to the base kernel preserves its source
     * multiplicities and custom operator representation. No target-energy
     * contraction, virial sign, or global reduction is performed here.
     */
    template <class Operator, class Source>
        requires detail::KernelOperatorContractible<Kernel, Operator, Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    contract(const detail::StrainOperators<Operator>& op, const Source& source) const
    {
        result_type result;
        for (std::size_t strain = 0; strain < 9; ++strain)
        {
            const auto value = detail::contract_with_kernel(kernel_, op.components[strain], source);
            for (std::size_t component = 0; component < Kernel::result_type::size; ++component)
                result.data()[component * 9 + strain] = value.data()[component];
        }
        return result;
    }

    /// Uniformity includes the base kernel's zero-mode strain response.
    [[nodiscard]] LIBEWALD_HOST_DEVICE bool zero_mode_is_uniform() const noexcept
    {
        return kernel_.zero_mode_is_uniform();
    }

    /// Source extents exposed through the shared static/runtime kernel interface.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto source_shape() const noexcept
    {
        return source_type::extents;
    }
    /// Result extents, preserving packing and wrapper axes.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto result_shape() const noexcept
    {
        return result_type::extents;
    }

   private:
    Kernel kernel_;
};
}  // namespace libewald
