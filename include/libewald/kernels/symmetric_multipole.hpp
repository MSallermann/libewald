#pragma once

/**
 * @file kernels/symmetric_multipole.hpp
 * @brief Ewald kernels using packed symmetric Cartesian multipoles.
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
 * @brief Multipole kernel with one source value per unordered Cartesian tuple.
 *
 * The source is symmetric by construction. Its operators keep the source axis
 * packed as well, so real-space and reciprocal-space contractions never
 * construct the redundant ``3^M`` Cartesian source tensor. The field axis is
 * also packed, with one unweighted value per symmetric Cartesian component.
 *
 * DerivativeOrder counts derivatives of the scalar potential: order zero
 * returns Tensor<Real>, order one returns its gradient, and order two its
 * Hessian. By default order one is grad(phi); select the runtime electric_field result
 * convention to return E directly and its derivatives at higher orders.
 * For D > 0 the result stores (D+1)(D+2)/2 symmetric Cartesian components.
 * The physical_potential convention includes the source sign (-1)^M;
 * raw_derivative omits it. Source normalization is supplied by the caller.
 */
template <std::size_t         MultipoleOrder,
          std::size_t         DerivativeOrder = 0,
          std::floating_point Real            = double>
class SymmetricMultipoleKernel
{
    static constexpr std::size_t field_rank    = DerivativeOrder;
    static constexpr std::size_t operator_rank = MultipoleOrder + field_rank;
    using PackedOperator = multipole::PackedSymmetricOperator<field_rank, MultipoleOrder, Real>;

   public:
    using scalar_type     = Real;
    using coordinate_type = Tensor<Real, 3>;
    using source_type     = multipole::SymmetricSource<MultipoleOrder, Real>;
    using result_type     = std::conditional_t<DerivativeOrder == 0,
                                               Tensor<Real>,
                                               SymmetricCartesianTensor<DerivativeOrder, Real>>;
    using real_space_operator_type = PackedOperator;
    using reciprocal_space_operator_type =
        std::conditional_t<operator_rank % 2 == 0,
                           PackedOperator,
                           SplitComplexOperator<PackedOperator, false, true>>;
    using self_operator_type                      = PackedOperator;
    using zero_mode_context_type                  = MultipoleZeroModeContext<Real>;
    static constexpr std::size_t multipole_order  = MultipoleOrder;
    static constexpr std::size_t derivative_order = DerivativeOrder;
    /// Rank of the fully symmetric field, independent of its single storage axis.
    static constexpr std::size_t symmetric_result_rank = field_rank;

    /** @brief Kernel type for an additional spatial derivative order. */
    template <std::size_t AdditionalOrder>
    using spatial_derivative_kernel =
        SymmetricMultipoleKernel<MultipoleOrder, DerivativeOrder + AdditionalOrder, Real>;

    /** @brief Construct a multipole kernel with runtime sign conventions.
     * @param alpha Positive Gaussian splitting parameter in inverse-length units.
     * @param options Source and result conventions, inherited by derivatives.
     * @pre electric_field results require DerivativeOrder >= 1.
     * The sign is included in operator construction, with no output conversion pass.
     */
    LIBEWALD_HOST_DEVICE explicit SymmetricMultipoleKernel(Real             alpha,
                                                           MultipoleOptions options = {}) noexcept
        : alpha_(alpha),
          options_(options),
          prefactor_((options.source_convention == MultipoleKernelConvention::raw_derivative
                          ? Real{1}
                          : (MultipoleOrder % 2 == 0 ? Real{1} : -Real{1})) *
                     (options.result_convention == MultipoleResultConvention::electric_field
                          ? -Real{1}
                          : Real{1}))
    {
        assert(DerivativeOrder > 0 ||
               options.result_convention != MultipoleResultConvention::electric_field);
        assert(alpha > 0);
    }

    /** @brief Construct the kernel used for an additional spatial derivative. */
    template <std::size_t AdditionalOrder>
    [[nodiscard]] LIBEWALD_HOST_DEVICE spatial_derivative_kernel<AdditionalOrder>
                                       spatial_derivative() const noexcept
    {
        return spatial_derivative_kernel<AdditionalOrder>(alpha_, options_);
    }

    [[nodiscard]] Real alpha() const noexcept { return alpha_; }

    /// Runtime conventions inherited by every additional derivative.
    [[nodiscard]] LIBEWALD_HOST_DEVICE MultipoleOptions options() const noexcept
    {
        return options_;
    }

    /// @brief Exact-type opt-in for the separable global reciprocal strain contraction.
    using reciprocal_strain_preparation_kernel = SymmetricMultipoleKernel;

    /// @brief Prepare source/field factors without a dense Cartesian product.
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_reciprocal_space(
        const coordinate_type& k) const noexcept
    {
        return prepare_reciprocal_strain(k).value;
    }

    /// @brief Prepare factors and their k-gradients for the global strain reduction.
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_reciprocal_strain(
        const coordinate_type& k) const noexcept
    {
        return multipole::detail::prepare_reciprocal_multipole<MultipoleOrder, field_rank, false>(
            k, alpha_, prefactor_);
    }

    /// @brief Exact-type opt-in for the standard packed matrix bilinear contraction.
    using reciprocal_bilinear_kernel = SymmetricMultipoleKernel;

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
    using real_space_preparation_kernel = SymmetricMultipoleKernel;

    /// Exact-type opt-in for contraction without an intermediate operator.
    using real_space_contraction_kernel = SymmetricMultipoleKernel;

    template <class Preparation, detail::TensorArgument Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    evaluate_real_space_prepared(const Preparation& geometry, const Source& source) const noexcept
    {
        return contract_real_space_prepared(geometry, prepare_real_space_source(source));
    }

    template <detail::TensorArgument Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    evaluate_real_space(const coordinate_type& r, const Source& source) const noexcept
    {
        return contract_real_space_prepared(prepare_real_space<0>(r),
                                            prepare_real_space_source(source));
    }

    template <detail::TensorArgument Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_real_space_source(
        const Source& source) const noexcept
    {
        std::array<Real, SymmetricCartesianLayout<MultipoleOrder>::component_count> packed{};
        const auto     offsets = detail::logical_offsets<0, Source::rank>(source);
        constexpr auto weights =
            multipole::detail::packed_source_multiplicities<MultipoleOrder, Real>();
        for (std::size_t i = 0; i < packed.size(); ++i)
            packed[i] = weights[i] * source.data()[offsets[i]];
        return packed;
    }

    template <std::size_t MaximumRank, class Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    contract_real_space_prepared(const detail::ShortRangePreparation<MaximumRank, Real>& prepared,
                                 const Source& source) const noexcept
    {
        const auto packed = detail::contract_short_range_unique<field_rank, MultipoleOrder>(
            prepared, source, prefactor_);
        result_type result;
        for (std::size_t i = 0; i < result_type::size; ++i) result.data()[i] = packed[i];
        return result;
    }

    /** @brief Prepare radial derivatives and coordinate powers for all bundle orders. */
    template <std::size_t AdditionalOrder>
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_real_space(
        const coordinate_type& displacement) const noexcept
    {
        return multipole::detail::prepare_short_range<operator_rank + AdditionalOrder>(
            alpha_, displacement);
    }

    /**
     * @brief Build this derivative order into caller-owned storage.
     * @param prepared Pair-local radial data shared by the derivative bundle.
     * @param output Destination for the packed operator.
     */
    template <std::size_t MaximumRank>
    LIBEWALD_HOST_DEVICE void real_space_prepared(
        const multipole::detail::ShortRangePreparation<MaximumRank, Real>& prepared,
        libewald::detail::kernel_output_t<real_space_operator_type>        output) const noexcept
    {
        const Real sign = prefactor_;
        libewald::detail::write_kernel_output(
            output,
            multipole::packed_short_range_operator<field_rank, MultipoleOrder>(prepared, sign));
    }

    LIBEWALD_HOST_DEVICE void real_space(
        const coordinate_type&                                      displacement,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        const auto prepared = prepare_real_space<0>(displacement);
        real_space_prepared(prepared, output);
    }

    LIBEWALD_HOST_DEVICE void real_space_strain(
        const coordinate_type&                                      displacement,
        std::size_t                                                 row,
        std::size_t                                                 column,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        const Real sign = prefactor_;
        libewald::detail::write_kernel_output(
            output,
            multipole::packed_short_range_strain_operator<field_rank, MultipoleOrder>(
                alpha_, displacement, row, column, sign));
    }

    LIBEWALD_HOST_DEVICE void reciprocal_space(
        const coordinate_type&                                            wavevector,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        Real wavevector_squared = Real{0};
        for (std::size_t axis = 0; axis < 3; ++axis)
            wavevector_squared += wavevector(axis) * wavevector(axis);
        assert(wavevector_squared > 0);
        const Real magnitude        = Real{4} * std::numbers::pi_v<Real> *
                                      std::exp(-wavevector_squared / (Real{4} * alpha_ * alpha_)) /
                                      wavevector_squared;
        constexpr std::size_t phase = operator_rank % 4;
        const Real            source_sign     = prefactor_;
        constexpr Real        derivative_sign = phase == 0 || phase == 1 ? Real{1} : -Real{1};
        const Real            prefactor       = source_sign * derivative_sign * magnitude;
        if constexpr (operator_rank % 2 == 0)
        {
            libewald::detail::write_kernel_output(
                output,
                multipole::packed_reciprocal_operator<field_rank, MultipoleOrder>(wavevector,
                                                                                  prefactor));
            return;
        }
        else
        {
            reciprocal_space_operator_type result;
            result.imaginary = multipole::packed_reciprocal_operator<field_rank, MultipoleOrder>(
                wavevector, prefactor);
            libewald::detail::write_kernel_output(output, result);
            return;
        }
    }

    LIBEWALD_HOST_DEVICE void reciprocal_space_strain(
        const coordinate_type&                                            wavevector,
        std::size_t                                                       row,
        std::size_t                                                       column,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        Real wavevector_squared = Real{0};
        for (std::size_t axis = 0; axis < 3; ++axis)
            wavevector_squared += wavevector(axis) * wavevector(axis);
        assert(wavevector_squared > 0);
        const Real magnitude        = Real{4} * std::numbers::pi_v<Real> *
                                      std::exp(-wavevector_squared / (Real{4} * alpha_ * alpha_)) /
                                      wavevector_squared;
        constexpr std::size_t phase = operator_rank % 4;
        const Real            source_sign     = prefactor_;
        constexpr Real        derivative_sign = phase == 0 || phase == 1 ? Real{1} : -Real{1};
        const Real            coefficient     = source_sign * derivative_sign * magnitude;
        const Real            radial_log_derivative =
            -Real{1} / (Real{2} * alpha_ * alpha_) - Real{2} / wavevector_squared;
        if constexpr (operator_rank % 2 == 0)
        {
            libewald::detail::write_kernel_output(
                output,
                multipole::packed_reciprocal_strain_operator<field_rank, MultipoleOrder>(
                    wavevector, row, column, coefficient, radial_log_derivative));
            return;
        }
        else
        {
            reciprocal_space_operator_type result;
            result.imaginary =
                multipole::packed_reciprocal_strain_operator<field_rank, MultipoleOrder>(
                    wavevector, row, column, coefficient, radial_log_derivative);
            libewald::detail::write_kernel_output(output, result);
            return;
        }
    }

    LIBEWALD_HOST_DEVICE void self(
        libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        const Real sign = prefactor_;
        libewald::detail::write_kernel_output(
            output, multipole::packed_self_operator<field_rank, MultipoleOrder>(alpha_, sign));
    }

    LIBEWALD_HOST_DEVICE void self_strain(
        std::size_t                                           row,
        std::size_t                                           column,
        libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        static_cast<void>(row);
        static_cast<void>(column);
        libewald::detail::write_kernel_output(output, self_operator_type{});
    }

    /** @brief Spherical-boundary potential or its Cartesian derivatives.
     * The potential is C M.r, with C=4*pi/((2*epsilon_ext+1)*V),
     * fixing its additive constant at the coordinate origin. Its gradient
     * is C M and higher derivatives vanish. Conducting boundaries give zero.
     * Charge-source M deforms with positions; dipole-source M stays fixed.
     */
    LIBEWALD_HOST_DEVICE void zero_mode(
        const zero_mode_context_type&                  context,
        const coordinate_type&                         position,
        libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        result_type result;
        if constexpr (DerivativeOrder <= 1 && MultipoleOrder <= 1)
        {
            assert(context.volume > Real{0});
            assert(context.external_permittivity >= Real{1});
            const Real sign = prefactor_ * (MultipoleOrder % 2 == 0 ? Real{1} : -Real{1});
            const Real prefactor =
                sign * Real{4} * std::numbers::pi_v<Real> /
                ((Real{2} * context.external_permittivity + Real{1}) * context.volume);
            for (std::size_t axis = 0; axis < 3; ++axis)
                if constexpr (DerivativeOrder == 0)
                    result.data()[0] += prefactor * context.total_dipole(axis) * position(axis);
                else
                    result.data()[axis] = prefactor * context.total_dipole(axis);
        }
        libewald::detail::write_kernel_output(output, result);
    }

    /** @brief Boundary response at fixed fractional position and Cartesian moments.
     * Includes target motion, volume change, and (for charge sources) the
     * deformation of the total dipole carried by the source positions.
     */
    LIBEWALD_HOST_DEVICE void zero_mode_strain(
        const zero_mode_context_type&                  context,
        const coordinate_type&                         position,
        std::size_t                                    row,
        std::size_t                                    column,
        libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        assert(row < 3 && column < 3);
        result_type result;
        if constexpr (DerivativeOrder <= 1 && MultipoleOrder <= 1)
        {
            result_type value;
            zero_mode(context, position, detail::kernel_output(value));
            if constexpr (DerivativeOrder == 0)
            {
                const Real sign = prefactor_ * (MultipoleOrder % 2 == 0 ? Real{1} : -Real{1});
                const Real prefactor =
                    sign * Real{4} * std::numbers::pi_v<Real> /
                    ((Real{2} * context.external_permittivity + Real{1}) * context.volume);
                result.data()[0] = (row == column ? -value.data()[0] : Real{0}) +
                                   prefactor * context.total_dipole(row) * position(column);
                if constexpr (MultipoleOrder == 0)
                    result.data()[0] += prefactor * context.total_dipole(column) * position(row);
            }
            else
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    result.data()[axis] = row == column ? -value.data()[axis] : Real{0};
                    if constexpr (MultipoleOrder == 0)
                        if (axis == row) result.data()[axis] += value.data()[column];
                }
        }
        libewald::detail::write_kernel_output(output, result);
    }

    template <class Operator, libewald::detail::TensorArgument Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type contract(const Operator& op,
                                                            const Source&   source) const noexcept
    {
        return multipole::
            contract_packed_operator<field_rank, MultipoleOrder, Operator, Source, result_type>(
                op, source);
    }

    template <class Operator, libewald::detail::TensorArgument Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    contract(const Operator&                                  op,
             const Source&                                    source,
             const TensorContractionLayout<Operator, Source>& layout) const noexcept
    {
        return multipole::
            contract_packed_operator<field_rank, MultipoleOrder, Operator, Source, result_type>(
                op, source, layout);
    }

    /** @brief Whether the boundary result and its strain response are independent of position.
     * A false result permits position dependence; true permits a single evaluation
     * at the origin followed by a broadcast, for every valid zero-mode context.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr bool zero_mode_is_uniform() const noexcept
    {
        return DerivativeOrder != 0 || MultipoleOrder > 1;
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
    /// Full packed real-space operator extents, with field axes followed by source axes.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto operator_shape() const noexcept
    {
        return real_space_operator_type::extents;
    }

   private:
    Real             alpha_;
    MultipoleOptions options_;
    Real             prefactor_;
};

static_assert(EwaldKernel<SymmetricMultipoleKernel<0>>);
static_assert(EwaldKernel<SymmetricMultipoleKernel<1>>);
static_assert(EwaldKernel<SymmetricMultipoleKernel<2>>);
static_assert(EwaldKernel<SymmetricMultipoleKernel<4>>);
}  // namespace libewald
