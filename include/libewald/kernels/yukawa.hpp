#pragma once

/**
 * @file kernels/yukawa.hpp
 * @brief Ewald kernel for the screened Coulomb, or Yukawa, interaction.
 */

#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/reciprocal_operator.hpp>
#include <libewald/core/tensor.hpp>
#include <limits>
#include <numbers>

namespace libewald
{
/**
 * @brief Gaussian Ewald splitting of the Yukawa charge kernel.
 *
 * The full interaction is
 *
 * @f[
 *   T(r) = \frac{\exp(-\kappa r)}{r}, \qquad \kappa > 0.
 * @f]
 *
 * For splitting parameter ``alpha``, the short-range real-space operator is
 *
 * @f[
 *   T_\mathrm{sr}(r) = \frac{1}{2r}\left[
 *     e^{\kappa r}\operatorname{erfc}\!\left(\alpha r+\frac{\kappa}{2\alpha}\right)
 *     + e^{-\kappa r}\operatorname{erfc}\!\left(\alpha r-\frac{\kappa}{2\alpha}\right)
 *   \right],
 * @f]
 *
 * and the Fourier-transformed long-range operator is
 *
 * @f[
 *   \widetilde T_\mathrm{lr}(k) =
 *   \frac{4\pi}{k^2+\kappa^2}
 *   \exp\!\left[-\frac{k^2+\kappa^2}{4\alpha^2}\right].
 * @f]
 *
 * Unlike the Coulomb kernel, the Yukawa kernel is integrable and has a finite
 * reciprocal zero mode. Its context therefore contains the total charge and
 * cell volume.
 */
template <std::floating_point Real = double>
class YukawaChargeKernel
{
   public:
    /// @brief Floating-point precision of this kernel.
    using scalar_type = Real;
    /// Three-dimensional displacement or reciprocal vector.
    using coordinate_type = Tensor<Real, 3>;
    /// Scalar point charge.
    using source_type = Tensor<Real>;
    /// Scalar screened electrostatic potential.
    using result_type = Tensor<Real>;
    /// Scalar short-range interaction operator.
    using real_space_operator_type = Tensor<Real>;
    /// Scalar reciprocal-space interaction operator.
    using reciprocal_space_operator_type = Tensor<Real>;
    /// Scalar self-interaction operator.
    using self_operator_type = Tensor<Real>;

    /** @brief Global information needed for the finite reciprocal zero mode. */
    struct zero_mode_context_type
    {
        Real total_charge = Real{0};  ///< Sum of all charges in the periodic cell.
        Real volume       = Real{1};  ///< Positive periodic-cell volume.
    };

    /**
     * @brief Construct a Yukawa charge kernel.
     * @param alpha Positive Gaussian splitting parameter in inverse-length units.
     * @param kappa Positive Yukawa screening parameter in inverse-length units.
     * @pre Both parameters are positive; checked by assertions in debug builds.
     */
    // Both scalar parameters are conventional parts of the kernel definition;
    // their order is documented above and exposed by name in the Python API.
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    YukawaChargeKernel(Real alpha, Real kappa) noexcept : alpha_(alpha), kappa_(kappa)
    {
        assert(alpha > Real{0});
        assert(kappa > Real{0});
    }

    /// @brief Return the Gaussian splitting parameter.
    [[nodiscard]] Real alpha() const noexcept { return alpha_; }

    /// @brief Return the inverse Yukawa screening length.
    [[nodiscard]] Real kappa() const noexcept { return kappa_; }

    /**
     * @brief Evaluate the short-range Yukawa operator.
     * @param displacement Nonzero real-space displacement vector.
     * @param output Destination for scalar short-range operator.
     * @pre The displacement norm is nonzero; checked in debug builds.
     */
    template <class Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    evaluate_real_space(const coordinate_type& r, const Source& source) const noexcept
    {
        result_type value;
        real_space(r, value.view());
        value() *= source();
        return value;
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_reciprocal_space(
        const coordinate_type& k) const noexcept
    {
        DenseReciprocalOperator<result_type, reciprocal_space_operator_type> result{};
        reciprocal_space(k, result.real.view());
        return result;
    }

    LIBEWALD_HOST_DEVICE void real_space(
        const coordinate_type&                                      displacement,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        const Real radius = vector_norm(displacement);
        assert(radius > Real{0});

        const Real               shift = kappa_ / (Real{2} * alpha_);
        real_space_operator_type result;
        result() = (scaled_erfc(kappa_ * radius, alpha_ * radius + shift) +
                    scaled_erfc(-kappa_ * radius, alpha_ * radius - shift)) /
                   (Real{2} * radius);
        libewald::detail::write_kernel_output(output, result);
    }

    /** @brief Short-range field operator derivative r_b dK/dr_a. */
    LIBEWALD_HOST_DEVICE void real_space_strain(
        const coordinate_type&                                      displacement,
        std::size_t                                                 row,
        std::size_t                                                 column,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        assert(row < 3 && column < 3);
        const Real radius_squared = squared_norm(displacement);
        assert(radius_squared > Real{0});
        const Real radius   = std::sqrt(radius_squared);
        const Real shift    = kappa_ / (Real{2} * alpha_);
        const Real first    = scaled_erfc(kappa_ * radius, alpha_ * radius + shift);
        const Real second   = scaled_erfc(-kappa_ * radius, alpha_ * radius - shift);
        const Real gaussian = std::exp(-alpha_ * alpha_ * radius_squared - shift * shift);
        const Real radial_force =
            (first + second) / (Real{2} * radius * radius * radius) -
            kappa_ * (first - second) / (Real{2} * radius_squared) +
            Real{2} * alpha_ * std::numbers::inv_sqrtpi_v<Real> * gaussian / radius_squared;

        real_space_operator_type result;
        result() = -radial_force * displacement(row) * displacement(column);
        libewald::detail::write_kernel_output(output, result);
    }

    /**
     * @brief Evaluate the Fourier-transformed long-range Yukawa operator.
     * @param wavevector Nonzero reciprocal-space vector.
     * @param output Destination for scalar reciprocal operator without the cell-volume factor.
     * @pre The wavevector norm is nonzero; use ``zero_mode`` for ``k = 0``.
     */
    LIBEWALD_HOST_DEVICE void reciprocal_space(
        const coordinate_type&                                            wavevector,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        const Real wavevector_squared = squared_norm(wavevector);
        assert(wavevector_squared > Real{0});

        reciprocal_space_operator_type result;
        const Real                     denominator = wavevector_squared + kappa_ * kappa_;
        result() = Real{4} * std::numbers::pi_v<Real> *
                   std::exp(-denominator / (Real{4} * alpha_ * alpha_)) / denominator;
        libewald::detail::write_kernel_output(output, result);
    }

    /** @brief Reciprocal field derivative -delta_ab K - k_a dK/dk_b; outer 1/V is supplied by the
     * plan. */
    LIBEWALD_HOST_DEVICE void reciprocal_space_strain(
        const coordinate_type&                                            wavevector,
        std::size_t                                                       row,
        std::size_t                                                       column,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        assert(row < 3 && column < 3);
        const Real wavevector_squared = squared_norm(wavevector);
        assert(wavevector_squared > Real{0});
        const Real denominator    = wavevector_squared + kappa_ * kappa_;
        const Real operator_value = Real{4} * std::numbers::pi_v<Real> *
                                    std::exp(-denominator / (Real{4} * alpha_ * alpha_)) /
                                    denominator;
        const Real radial_log_derivative =
            -Real{1} / (Real{2} * alpha_ * alpha_) - Real{2} / denominator;

        reciprocal_space_operator_type result;
        result() = -(row == column ? operator_value : Real{0}) -
                   operator_value * radial_log_derivative * wavevector(row) * wavevector(column);
        libewald::detail::write_kernel_output(output, result);
    }

    /**
     * @brief Evaluate the smooth long-range kernel at zero displacement.
     * @param output Destination for value subtracted to remove each charge's self interaction.
     *
     * The returned value is
     *
     * @f[
     *   \frac{2\alpha}{\sqrt{\pi}}
     *   e^{-\kappa^2/(4\alpha^2)}
     *   - \kappa\operatorname{erfc}\!\left(\frac{\kappa}{2\alpha}\right).
     * @f]
     */
    LIBEWALD_HOST_DEVICE void self(
        libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        const Real         shift = kappa_ / (Real{2} * alpha_);
        self_operator_type result;

        if (shift < Real{12})
        {
            result() =
                Real{2} * alpha_ * std::numbers::inv_sqrtpi_v<Real> * std::exp(-shift * shift) -
                kappa_ * std::erfc(shift);
            libewald::detail::write_kernel_output(output, result);
            return;
        }

        // This asymptotic form avoids cancellation between the two terms when
        // the screening length is much shorter than the Gaussian width.
        const Real inverse_shift_squared = Real{1} / (shift * shift);
        const Real series =
            Real{1} - Real{1.5} * inverse_shift_squared +
            Real{3.75} * inverse_shift_squared * inverse_shift_squared -
            Real{13.125} * inverse_shift_squared * inverse_shift_squared * inverse_shift_squared +
            Real{59.0625} * inverse_shift_squared * inverse_shift_squared * inverse_shift_squared *
                inverse_shift_squared;
        result() = alpha_ * std::numbers::inv_sqrtpi_v<Real> * std::exp(-shift * shift) *
                   inverse_shift_squared * series;
        libewald::detail::write_kernel_output(output, result);
    }

    /// @brief Self operator is independent of the cell at fixed alpha.
    LIBEWALD_HOST_DEVICE void self_strain(
        std::size_t                                           row,
        std::size_t                                           column,
        libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        assert(row < 3 && column < 3);
        libewald::detail::write_kernel_output(output, self_operator_type{});
    }

    /**
     * @brief Evaluate the finite reciprocal zero-mode contribution.
     * @param context Total charge and periodic-cell volume.
     * @param position Target coordinate; ignored because the result is uniform.
     * @param output Destination for uniform Yukawa potential from the ``k = 0`` Fourier mode.
     * @pre The context volume is positive; checked in debug builds.
     */
    LIBEWALD_HOST_DEVICE void zero_mode(
        const zero_mode_context_type&                  context,
        const coordinate_type&                         position,
        libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        static_cast<void>(position);
        assert(context.volume > Real{0});
        const Real kappa_squared = kappa_ * kappa_;

        result_type result;
        result() = Real{4} * std::numbers::pi_v<Real> *
                   std::exp(-kappa_squared / (Real{4} * alpha_ * alpha_)) * context.total_charge /
                   (kappa_squared * context.volume);
        libewald::detail::write_kernel_output(output, result);
    }

    /// @brief Zero-mode field derivative at fixed total source, including the volume response.
    LIBEWALD_HOST_DEVICE void zero_mode_strain(
        const zero_mode_context_type&                  context,
        const coordinate_type&                         position,
        std::size_t                                    row,
        std::size_t                                    column,
        libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        static_cast<void>(position);
        assert(row < 3 && column < 3);
        result_type result;
        if (row == column)
        {
            zero_mode(context, position, detail::kernel_output(result));
            result() = -result();
        }
        libewald::detail::write_kernel_output(output, result);
    }

    /// The zero mode and its strain response are independent of target position.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr bool zero_mode_is_uniform() const noexcept
    {
        return true;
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
    [[nodiscard]] LIBEWALD_HOST_DEVICE static Real squared_norm(
        const coordinate_type& vector) noexcept
    {
        Real result = Real{0};
        for (std::size_t axis = 0; axis < coordinate_type::size; ++axis)
        {
            result += vector(axis) * vector(axis);
        }
        return result;
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE static Real vector_norm(
        const coordinate_type& vector) noexcept
    {
        return std::sqrt(squared_norm(vector));
    }

    /** Evaluate ``exp(exponent) * erfc(argument)`` without overflow. */
    [[nodiscard]] LIBEWALD_HOST_DEVICE static Real scaled_erfc(Real exponent,
                                                               Real argument) noexcept
    {
        // Switch before erfc underflows in the selected precision.
        constexpr Real threshold = std::numeric_limits<Real>::digits <= 24 ? Real{8} : Real{26};
        if (argument < threshold)
        {
            return std::exp(exponent) * std::erfc(argument);
        }

        // erfc(argument) underflows for large positive arguments even when the
        // scaled product is representable. Use the asymptotic erfcx series.
        const Real inverse_squared = Real{1} / (argument * argument);
        const Real series =
            Real{1} - Real{0.5} * inverse_squared + Real{0.75} * inverse_squared * inverse_squared -
            Real{1.875} * inverse_squared * inverse_squared * inverse_squared +
            Real{6.5625} * inverse_squared * inverse_squared * inverse_squared * inverse_squared;
        return std::exp(exponent - argument * argument) * series *
               std::numbers::inv_sqrtpi_v<Real> / argument;
    }

    Real alpha_;
    Real kappa_;
};

static_assert(EwaldKernel<YukawaChargeKernel<>>);

}  // namespace libewald
