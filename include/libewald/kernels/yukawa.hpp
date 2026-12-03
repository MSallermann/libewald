#pragma once

/**
 * @file yukawa.hpp
 * @brief Ewald kernel for the screened Coulomb, or Yukawa, interaction.
 */

#include <cassert>
#include <cmath>
#include <cstddef>
#include <libewald/kernel.hpp>
#include <libewald/tensor.hpp>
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
class YukawaChargeKernel
{
   public:
    /// Three-dimensional displacement or reciprocal vector.
    using coordinate_type = Tensor<double, 3>;
    /// Scalar point charge.
    using source_type = Tensor<double>;
    /// Scalar screened electrostatic potential.
    using result_type = Tensor<double>;
    /// Scalar short-range interaction operator.
    using real_space_operator_type = Tensor<double>;
    /// Scalar reciprocal-space interaction operator.
    using reciprocal_space_operator_type = Tensor<double>;
    /// Scalar self-interaction operator.
    using self_operator_type = Tensor<double>;

    /** @brief Global information needed for the finite reciprocal zero mode. */
    struct zero_mode_context_type
    {
        double total_charge = 0.0;  ///< Sum of all charges in the periodic cell.
        double volume       = 1.0;  ///< Positive periodic-cell volume.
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
    YukawaChargeKernel(double alpha, double kappa) noexcept : alpha_(alpha), kappa_(kappa)
    {
        assert(alpha > 0.0);
        assert(kappa > 0.0);
    }

    /// @brief Return the Gaussian splitting parameter.
    [[nodiscard]] double alpha() const noexcept { return alpha_; }

    /// @brief Return the inverse Yukawa screening length.
    [[nodiscard]] double kappa() const noexcept { return kappa_; }

    /**
     * @brief Evaluate the short-range Yukawa operator.
     * @param displacement Nonzero real-space displacement vector.
     * @return Scalar short-range operator.
     * @pre The displacement norm is nonzero; checked in debug builds.
     */
    [[nodiscard]] real_space_operator_type real_space(
        const coordinate_type& displacement) const noexcept
    {
        const double radius = vector_norm(displacement);
        assert(radius > 0.0);

        const double             shift = kappa_ / (2.0 * alpha_);
        real_space_operator_type result;
        result() = (scaled_erfc(kappa_ * radius, alpha_ * radius + shift) +
                    scaled_erfc(-kappa_ * radius, alpha_ * radius - shift)) /
                   (2.0 * radius);
        return result;
    }

    /**
     * @brief Return the real-space pair virial operator.
     *
     * The returned tensor multiplies ``q_i * q_j`` and includes the
     * displacement factor from differentiating the short-range pair energy
     * with respect to a homogeneous cell strain.
     */
    [[nodiscard]] Tensor<double, 3, 3> real_space_virial(
        const coordinate_type& displacement) const noexcept
    {
        const double radius_squared = squared_norm(displacement);
        assert(radius_squared > 0.0);
        const double radius   = std::sqrt(radius_squared);
        const double shift    = kappa_ / (2.0 * alpha_);
        const double first    = scaled_erfc(kappa_ * radius, alpha_ * radius + shift);
        const double second   = scaled_erfc(-kappa_ * radius, alpha_ * radius - shift);
        const double gaussian = std::exp(-alpha_ * alpha_ * radius_squared - shift * shift);
        const double radial_force =
            (first + second) / (2.0 * radius * radius * radius) -
            kappa_ * (first - second) / (2.0 * radius_squared) +
            2.0 * alpha_ * std::numbers::inv_sqrtpi * gaussian / radius_squared;

        Tensor<double, 3, 3> result;
        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                result(row, column) = radial_force * displacement(row) * displacement(column);
            }
        }
        return result;
    }

    /**
     * @brief Evaluate the Fourier-transformed long-range Yukawa operator.
     * @param wavevector Nonzero reciprocal-space vector.
     * @return Scalar reciprocal operator without the cell-volume factor.
     * @pre The wavevector norm is nonzero; use ``zero_mode`` for ``k = 0``.
     */
    [[nodiscard]] reciprocal_space_operator_type reciprocal_space(
        const coordinate_type& wavevector) const noexcept
    {
        const double wavevector_squared = squared_norm(wavevector);
        assert(wavevector_squared > 0.0);

        reciprocal_space_operator_type result;
        const double                   denominator = wavevector_squared + kappa_ * kappa_;
        result() =
            4.0 * std::numbers::pi * std::exp(-denominator / (4.0 * alpha_ * alpha_)) / denominator;
        return result;
    }

    /**
     * @brief Return the reciprocal-space pair virial operator.
     *
     * This is the derivative of the ``1 / V`` weighted reciprocal energy mode
     * with respect to a homogeneous strain, excluding the common ``1 / (2V)``
     * structure-factor prefactor applied by the summation routine.
     */
    [[nodiscard]] Tensor<double, 3, 3> reciprocal_space_virial(
        const coordinate_type& wavevector) const noexcept
    {
        const double wavevector_squared = squared_norm(wavevector);
        assert(wavevector_squared > 0.0);
        const double denominator = wavevector_squared + kappa_ * kappa_;
        const double operator_value =
            4.0 * std::numbers::pi * std::exp(-denominator / (4.0 * alpha_ * alpha_)) / denominator;
        const double radial_log_derivative = -1.0 / (2.0 * alpha_ * alpha_) - 2.0 / denominator;

        Tensor<double, 3, 3> result;
        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                result(row, column) =
                    (row == column ? operator_value : 0.0) +
                    operator_value * radial_log_derivative * wavevector(row) * wavevector(column);
            }
        }
        return result;
    }

    /**
     * @brief Evaluate the smooth long-range kernel at zero displacement.
     * @return Value subtracted to remove each charge's self interaction.
     *
     * The returned value is
     *
     * @f[
     *   \frac{2\alpha}{\sqrt{\pi}}
     *   e^{-\kappa^2/(4\alpha^2)}
     *   - \kappa\operatorname{erfc}\!\left(\frac{\kappa}{2\alpha}\right).
     * @f]
     */
    [[nodiscard]] self_operator_type self() const noexcept
    {
        const double       shift = kappa_ / (2.0 * alpha_);
        self_operator_type result;

        if (shift < 12.0)
        {
            result() = 2.0 * alpha_ * std::numbers::inv_sqrtpi * std::exp(-shift * shift) -
                       kappa_ * std::erfc(shift);
            return result;
        }

        // This asymptotic form avoids cancellation between the two terms when
        // the screening length is much shorter than the Gaussian width.
        const double inverse_shift_squared = 1.0 / (shift * shift);
        const double series =
            1.0 - 1.5 * inverse_shift_squared +
            3.75 * inverse_shift_squared * inverse_shift_squared -
            13.125 * inverse_shift_squared * inverse_shift_squared * inverse_shift_squared +
            59.0625 * inverse_shift_squared * inverse_shift_squared * inverse_shift_squared *
                inverse_shift_squared;
        result() = alpha_ * std::numbers::inv_sqrtpi * std::exp(-shift * shift) *
                   inverse_shift_squared * series;
        return result;
    }

    /// @brief Return the cell derivative of the self-energy operator.
    [[nodiscard]] Tensor<double, 3, 3> self_virial() const noexcept { return {}; }

    /**
     * @brief Evaluate the finite reciprocal zero-mode contribution.
     * @param context Total charge and periodic-cell volume.
     * @return Uniform Yukawa potential from the ``k = 0`` Fourier mode.
     * @pre The context volume is positive; checked in debug builds.
     */
    [[nodiscard]] result_type zero_mode(const zero_mode_context_type& context) const noexcept
    {
        assert(context.volume > 0.0);
        const double kappa_squared = kappa_ * kappa_;

        result_type result;
        result() = 4.0 * std::numbers::pi * std::exp(-kappa_squared / (4.0 * alpha_ * alpha_)) *
                   context.total_charge / (kappa_squared * context.volume);
        return result;
    }

    /**
     * @brief Return the Yukawa zero-mode virial.
     * @param context Total charge and periodic-cell volume.
     * @return Isotropic virial of the finite zero-mode energy.
     */
    [[nodiscard]] Tensor<double, 3, 3> zero_mode_virial(
        const zero_mode_context_type& context) const noexcept
    {
        assert(context.volume > 0.0);
        const double kappa_squared = kappa_ * kappa_;
        const double zero_operator = 4.0 * std::numbers::pi *
                                     std::exp(-kappa_squared / (4.0 * alpha_ * alpha_)) /
                                     kappa_squared;
        const double zero_energy =
            0.5 * zero_operator * context.total_charge * context.total_charge / context.volume;

        Tensor<double, 3, 3> result;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            result(axis, axis) = zero_energy;
        }
        return result;
    }

   private:
    [[nodiscard]] static double squared_norm(const coordinate_type& vector) noexcept
    {
        double result = 0.0;
        for (std::size_t axis = 0; axis < coordinate_type::size; ++axis)
        {
            result += vector(axis) * vector(axis);
        }
        return result;
    }

    [[nodiscard]] static double vector_norm(const coordinate_type& vector) noexcept
    {
        return std::sqrt(squared_norm(vector));
    }

    /** Evaluate ``exp(exponent) * erfc(argument)`` without overflow. */
    [[nodiscard]] static double scaled_erfc(double exponent, double argument) noexcept
    {
        if (argument < 26.0)
        {
            return std::exp(exponent) * std::erfc(argument);
        }

        // erfc(argument) underflows for large positive arguments even when the
        // scaled product is representable. Use the asymptotic erfcx series.
        const double inverse_squared = 1.0 / (argument * argument);
        const double series          = 1.0 - 0.5 * inverse_squared +
                                       0.75 * inverse_squared * inverse_squared -
                                       1.875 * inverse_squared * inverse_squared * inverse_squared;
        return std::exp(exponent - argument * argument) * series * std::numbers::inv_sqrtpi /
               argument;
    }

    double alpha_;
    double kappa_;
};

static_assert(EwaldKernel<YukawaChargeKernel>);

}  // namespace libewald
