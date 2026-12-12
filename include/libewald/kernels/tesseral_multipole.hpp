#pragma once

/**
 * @file kernels/tesseral_multipole.hpp
 * @brief Ewald kernels using real tesseral multipole moments.
 */

#include <cassert>
#include <concepts>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/symmetric_cartesian.hpp>
#include <libewald/detail/kernel_contraction.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/multipole_conversion.hpp>
#include <libewald/kernels/multipole_reciprocal.hpp>
#include <numbers>
#include <type_traits>

namespace libewald
{
/**
 * @brief Multipole kernel with real spherical-harmonic source components.
 *
 * A rank-``M`` source has ``2*M + 1`` components ordered as ``m=0`` followed
 * by cosine/sine pairs ``(1c, 1s, 2c, 2s, ...)``.  The corresponding Cartesian
 * tensor is symmetric and traceless.  Operators use the same compact source
 * axis, so the real-space path evaluates only independent source components.
 * The result and operator field axis are packed symmetric Cartesian tensors;
 * no tracelessness constraint is imposed on the field.
 */
template <std::size_t               MultipoleOrder,
          std::size_t               DerivativeOrder = 0,
          MultipoleKernelConvention Convention      = MultipoleKernelConvention::physical_field,
          std::floating_point       Real            = double>
class TesseralMultipoleKernel
{
    static constexpr std::size_t field_rank    = DerivativeOrder + 1;
    static constexpr std::size_t operator_rank = MultipoleOrder + field_rank;
    using TesseralOperator = multipole::TesseralOperator<field_rank, MultipoleOrder, Real>;

   public:
    using scalar_type              = Real;
    using coordinate_type          = Tensor<Real, 3>;
    using source_type              = multipole::TesseralSource<MultipoleOrder, Real>;
    using result_type              = SymmetricCartesianTensor<DerivativeOrder + 1, Real>;
    using real_space_operator_type = TesseralOperator;
    using reciprocal_space_operator_type =
        std::conditional_t<operator_rank % 2 == 0,
                           TesseralOperator,
                           SplitComplexOperator<TesseralOperator, false, true>>;
    using self_operator_type                      = TesseralOperator;
    using zero_mode_context_type                  = MultipoleZeroModeContext<Real>;
    static constexpr std::size_t multipole_order  = MultipoleOrder;
    static constexpr std::size_t derivative_order = DerivativeOrder;
    /// Rank of the fully symmetric field, independent of its single storage axis.
    static constexpr std::size_t symmetric_result_rank = field_rank;

    /** @brief Kernel type for an additional spatial derivative order. */
    template <std::size_t AdditionalOrder>
    using spatial_derivative_kernel = TesseralMultipoleKernel<MultipoleOrder,
                                                              DerivativeOrder + AdditionalOrder,
                                                              Convention,
                                                              Real>;

    LIBEWALD_HOST_DEVICE explicit TesseralMultipoleKernel(Real alpha) noexcept : alpha_(alpha)
    {
        assert(alpha > 0);
    }

    /** @brief Construct the kernel used for an additional spatial derivative. */
    template <std::size_t AdditionalOrder>
    [[nodiscard]] LIBEWALD_HOST_DEVICE spatial_derivative_kernel<AdditionalOrder>
                                       spatial_derivative() const noexcept
    {
        return spatial_derivative_kernel<AdditionalOrder>(alpha_);
    }

    [[nodiscard]] Real alpha() const noexcept { return alpha_; }

    /// @brief Exact-type opt-in for separable prepared Fourier operators.
    using reciprocal_preparation_kernel = TesseralMultipoleKernel;

    /// @brief Prepare source/field factors without a dense Cartesian product.
    [[nodiscard]] auto prepare_reciprocal_space(const coordinate_type& k) const noexcept
    {
        return prepare_reciprocal_strain(k).value;
    }

    /// @brief Prepare factors and their k-gradients for the global strain reduction.
    [[nodiscard]] auto prepare_reciprocal_strain(const coordinate_type& k) const noexcept
    {
        return multipole::detail::
            prepare_reciprocal_multipole<MultipoleOrder, field_rank, true, Convention>(k, alpha_);
    }

    /// @brief Exact-type opt-in for the standard packed matrix bilinear contraction.
    using reciprocal_bilinear_kernel = TesseralMultipoleKernel;

    /// @brief Contract all nine reciprocal strains without field-response temporaries.
    template <class Operator>
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto contract_reciprocal_strain_bilinear(
        const Operator&    op,
        const source_type& sr,
        const source_type& si,
        const result_type& tr,
        const result_type& ti) const noexcept
    {
        return multipole::contract_strain_bilinear<result_type::size, source_type::size>(
            op, sr, si, tr, ti);
    }

    /** @brief Exact kernel type opting into shared real-space bundle preparation.
     * Derived kernels must opt in explicitly after preserving their own radial law.
     */
    using real_space_preparation_kernel = TesseralMultipoleKernel;

    /** @brief Prepare radial derivatives and coordinate powers for all bundle orders. */
    template <std::size_t AdditionalOrder>
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_real_space(
        const coordinate_type& displacement) const noexcept
    {
        return multipole::detail::prepare_short_range<operator_rank + AdditionalOrder>(
            alpha_, displacement);
    }

    /** @brief Build this derivative order from a shared pair preparation. */
    template <std::size_t MaximumRank>
    [[nodiscard]] LIBEWALD_HOST_DEVICE real_space_operator_type real_space_prepared(
        const multipole::detail::ShortRangePreparation<MaximumRank, Real>& prepared) const noexcept
    {
        constexpr Real sign = Convention == MultipoleKernelConvention::raw_derivative
                                  ? Real{1}
                                  : (MultipoleOrder % 2 == 0 ? -Real{1} : Real{1});
        return multipole::tesseral_short_range_operator<field_rank, MultipoleOrder>(prepared, sign);
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE real_space_operator_type
    real_space(const coordinate_type& displacement) const noexcept
    {
        constexpr Real sign = Convention == MultipoleKernelConvention::raw_derivative
                                  ? Real{1}
                                  : (MultipoleOrder % 2 == 0 ? -Real{1} : Real{1});
        return multipole::tesseral_short_range_operator<field_rank, MultipoleOrder>(
            alpha_, displacement, sign);
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE real_space_operator_type real_space_strain(
        const coordinate_type& displacement, std::size_t row, std::size_t column) const noexcept
    {
        constexpr Real sign = Convention == MultipoleKernelConvention::raw_derivative
                                  ? Real{1}
                                  : (MultipoleOrder % 2 == 0 ? -Real{1} : Real{1});
        return multipole::tesseral_short_range_strain_operator<field_rank, MultipoleOrder>(
            alpha_, displacement, row, column, sign);
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE reciprocal_space_operator_type
    reciprocal_space(const coordinate_type& wavevector) const noexcept
    {
        Real wavevector_squared = Real{0};
        for (std::size_t axis = 0; axis < 3; ++axis)
            wavevector_squared += wavevector(axis) * wavevector(axis);
        assert(wavevector_squared > 0);
        const Real magnitude        = Real{4} * std::numbers::pi_v<Real> *
                                      std::exp(-wavevector_squared / (Real{4} * alpha_ * alpha_)) /
                                      wavevector_squared;
        constexpr std::size_t phase = operator_rank % 4;
        constexpr Real        source_sign = Convention == MultipoleKernelConvention::raw_derivative
                                                ? Real{1}
                                                : (MultipoleOrder % 2 == 0 ? -Real{1} : Real{1});
        constexpr Real        derivative_sign = phase == 0 || phase == 1 ? Real{1} : -Real{1};
        const Real            prefactor       = source_sign * derivative_sign * magnitude;
        if constexpr (operator_rank % 2 == 0)
            return multipole::tesseral_reciprocal_operator<field_rank, MultipoleOrder>(wavevector,
                                                                                       prefactor);
        else
        {
            reciprocal_space_operator_type result;
            result.imaginary = multipole::tesseral_reciprocal_operator<field_rank, MultipoleOrder>(
                wavevector, prefactor);
            return result;
        }
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE reciprocal_space_operator_type reciprocal_space_strain(
        const coordinate_type& wavevector, std::size_t row, std::size_t column) const noexcept
    {
        Real wavevector_squared = Real{0};
        for (std::size_t axis = 0; axis < 3; ++axis)
            wavevector_squared += wavevector(axis) * wavevector(axis);
        assert(wavevector_squared > 0);
        const Real magnitude        = Real{4} * std::numbers::pi_v<Real> *
                                      std::exp(-wavevector_squared / (Real{4} * alpha_ * alpha_)) /
                                      wavevector_squared;
        constexpr std::size_t phase = operator_rank % 4;
        constexpr Real        source_sign = Convention == MultipoleKernelConvention::raw_derivative
                                                ? Real{1}
                                                : (MultipoleOrder % 2 == 0 ? -Real{1} : Real{1});
        constexpr Real        derivative_sign = phase == 0 || phase == 1 ? Real{1} : -Real{1};
        const Real            coefficient     = source_sign * derivative_sign * magnitude;
        const Real            radial_log_derivative =
            -Real{1} / (Real{2} * alpha_ * alpha_) - Real{2} / wavevector_squared;
        const auto packed =
            multipole::packed_reciprocal_strain_operator<field_rank, MultipoleOrder>(
                wavevector, row, column, coefficient, radial_log_derivative);
        if constexpr (operator_rank % 2 == 0)
            return multipole::tesseral_from_packed_operator<field_rank, MultipoleOrder, Real>(
                packed);
        else
        {
            reciprocal_space_operator_type result;
            result.imaginary =
                multipole::tesseral_from_packed_operator<field_rank, MultipoleOrder, Real>(packed);
            return result;
        }
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE self_operator_type self() const noexcept
    {
        constexpr Real sign = Convention == MultipoleKernelConvention::raw_derivative
                                  ? Real{1}
                                  : (MultipoleOrder % 2 == 0 ? -Real{1} : Real{1});
        return multipole::tesseral_from_packed_operator<field_rank, MultipoleOrder, Real>(
            multipole::packed_self_operator<field_rank, MultipoleOrder>(alpha_, sign));
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE self_operator_type
    self_strain(std::size_t row, std::size_t column) const noexcept
    {
        static_cast<void>(row);
        static_cast<void>(column);
        return {};
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    zero_mode(const zero_mode_context_type& context) const noexcept
    {
        if constexpr (DerivativeOrder == 0 && MultipoleOrder <= 1)
        {
            assert(context.volume > Real{0});
            assert(context.external_permittivity >= Real{1});
            const Real prefactor =
                -Real{4} * std::numbers::pi_v<Real> /
                ((Real{2} * context.external_permittivity + Real{1}) * context.volume);
            result_type result;
            for (std::size_t axis = 0; axis < 3; ++axis)
                result(axis) = prefactor * context.total_dipole(axis);
            return result;
        }
        else
        {
            static_cast<void>(context);
            return {};
        }
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type zero_mode_strain(
        const zero_mode_context_type& context, std::size_t row, std::size_t column) const noexcept
    {
        assert(row < 3 && column < 3);
        result_type result;
        if constexpr (DerivativeOrder == 0 && MultipoleOrder <= 1)
        {
            const auto field = zero_mode(context);
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                result(axis) = row == column ? -field(axis) : Real{0};
                if constexpr (MultipoleOrder == 0)
                    if (axis == row) result(axis) += field(column);
            }
        }
        return result;
    }

    template <class Operator, libewald::detail::TensorArgument Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type contract(const Operator& op,
                                                            const Source&   source) const noexcept
    {
        return multipole::
            contract_tesseral_operator<field_rank, MultipoleOrder, Operator, Source, result_type>(
                op, source);
    }

    template <class Operator, libewald::detail::TensorArgument Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    contract(const Operator&                                  op,
             const Source&                                    source,
             const TensorContractionLayout<Operator, Source>& layout) const noexcept
    {
        return multipole::
            contract_tesseral_operator<field_rank, MultipoleOrder, Operator, Source, result_type>(
                op, source, layout);
    }

   private:
    Real alpha_;
};

static_assert(EwaldKernel<TesseralMultipoleKernel<0>>);
static_assert(EwaldKernel<TesseralMultipoleKernel<1>>);
static_assert(EwaldKernel<TesseralMultipoleKernel<2>>);
static_assert(EwaldKernel<TesseralMultipoleKernel<4>>);
}  // namespace libewald
