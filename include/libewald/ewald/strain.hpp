#pragma once

/**
 * @file ewald/strain.hpp
 * @brief Adapt analytical cell-deformation derivatives to ordinary Ewald plans.
 */

#include <array>
#include <concepts>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor.hpp>
#include <libewald/detail/kernel_contraction.hpp>
#include <utility>

namespace libewald
{
/**
 * @brief Kernel providing all four analytical cell-deformation contributions.
 *
 * Derivatives are with respect to epsilon_ab in A' = (I + epsilon) A, at
 * fixed fractional particle positions, Cartesian sources, and kernel parameters.
 * All nine components are independent; epsilon need not be symmetric.
 * Reciprocal hooks include the derivative of 1/V, but leave the ordinary
 * outer 1/V factor to the evaluator. Zero-mode hooks differentiate both the
 * field and the cell-dependent global quantities in their context.
 */
template <class Kernel>
concept StrainKernel =
    EwaldKernel<Kernel> && requires(const Kernel&                                  kernel,
                                    const typename Kernel::coordinate_type&        coordinate,
                                    const typename Kernel::zero_mode_context_type& context,
                                    std::size_t                                    a,
                                    std::size_t                                    b) {
        {
            kernel.real_space_strain(coordinate, a, b)
        } noexcept -> std::same_as<typename Kernel::real_space_operator_type>;
        {
            kernel.reciprocal_space_strain(coordinate, a, b)
        } noexcept -> std::same_as<typename Kernel::reciprocal_space_operator_type>;
        { kernel.self_strain(a, b) } noexcept -> std::same_as<typename Kernel::self_operator_type>;
        {
            kernel.zero_mode_strain(context, a, b)
        } noexcept -> std::same_as<typename Kernel::result_type>;
    };

namespace detail
{
template <class TensorType, std::size_t... Axes>
auto strain_result(std::index_sequence<Axes...>)
    -> Tensor<typename TensorType::value_type, TensorType::extents[Axes]..., 3, 3>;

template <class TensorType>
using strain_result_t =
    decltype(strain_result<TensorType>(std::make_index_sequence<TensorType::rank>{}));

// Keep the base operator representation, including packed/custom operators.
// Strain axes belong after the result axes, not after the source axes.
template <class Operator>
struct StrainOperators
{
    std::array<Operator, 9> components;
};

template <class Operator>
struct StrainReciprocalOperator
{
    using type = StrainOperators<Operator>;
};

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

    /// @brief Own a copy of the kernel whose analytical hooks define the response.
    explicit StrainDerivativeKernel(Kernel kernel) : kernel_(std::move(kernel)) {}

    /// @brief Borrow the wrapped kernel for opt-in bilinear contractions.
    [[nodiscard]] LIBEWALD_HOST_DEVICE const Kernel& kernel() const noexcept { return kernel_; }

    /// @brief Evaluate r_b dK/dr_a, plus any explicit cell dependence supplied by the kernel.
    [[nodiscard]] LIBEWALD_HOST_DEVICE real_space_operator_type
    real_space(const coordinate_type& r) const noexcept
    {
        real_space_operator_type result;
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b)
                result.components[3 * a + b] = kernel_.real_space_strain(r, a, b);
        return result;
    }

    /// @brief Evaluate -delta_ab K - k_a dK/dk_b, including any explicit cell response.
    [[nodiscard]] LIBEWALD_HOST_DEVICE reciprocal_space_operator_type
    reciprocal_space(const coordinate_type& k) const noexcept
    {
        reciprocal_space_operator_type result;
        for (std::size_t a = 0; a < 3; ++a)
        {
            for (std::size_t b = 0; b < 3; ++b)
            {
                const auto op = kernel_.reciprocal_space_strain(k, a, b);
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
        return result;
    }

    /// @brief Derivative of the self operator; the evaluator subtracts this contribution.
    [[nodiscard]] self_operator_type self() const noexcept
    {
        self_operator_type result;
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b)
                result.components[3 * a + b] = kernel_.self_strain(a, b);
        return result;
    }

    /// @brief Derivative of the full zero-mode field, including context variation.
    [[nodiscard]] result_type zero_mode(const zero_mode_context_type& context) const noexcept
    {
        result_type result;
        for (std::size_t a = 0; a < 3; ++a)
        {
            for (std::size_t b = 0; b < 3; ++b)
            {
                const auto value = kernel_.zero_mode_strain(context, a, b);
                for (std::size_t component = 0; component < Kernel::result_type::size; ++component)
                    result.data()[component * 9 + 3 * a + b] = value.data()[component];
            }
        }
        return result;
    }

    /// @brief Apply each operator using the wrapped kernel's contraction customization.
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

   private:
    Kernel kernel_;
};
}  // namespace libewald
