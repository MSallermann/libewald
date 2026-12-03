#pragma once

/**
 * @file coulomb_potential.hpp
 * @brief Ewald kernel for Coulomb interactions between scalar charges.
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
 * @brief Gaussian Ewald splitting of the Coulomb potential kernel.
 *
 * The full kernel is ``1 / r``. For splitting parameter ``alpha``, this class
 * provides the real-space kernel
 *
 * @f[
 *   T_\mathrm{sr}(r) = \frac{\operatorname{erfc}(\alpha r)}{r},
 * @f]
 *
 * and the reciprocal-space long-range kernel
 *
 * @f[
 *   \widetilde{T}_\mathrm{lr}(k) =
 *   \frac{4\pi}{k^2}\exp\!\left(-\frac{k^2}{4\alpha^2}\right).
 * @f]
 *
 * The zero reciprocal mode is set to zero, fixing the average potential. This
 * convention requires a neutral periodic cell or a separately defined uniform
 * neutralizing background.
 */
class CoulombPotentialKernel
{
   public:
    /// Three-dimensional displacement or reciprocal vector.
    using coordinate_type = Tensor<double, 3>;
    /// Scalar point charge source.
    using source_type = Tensor<double>;
    /// Scalar electrostatic potential.
    using result_type = Tensor<double>;
    /// Scalar short-range interaction operator.
    using real_space_operator_type = Tensor<double>;
    /// Scalar reciprocal-space interaction operator.
    using reciprocal_space_operator_type = Tensor<double>;
    /// Scalar self-interaction operator.
    using self_operator_type = Tensor<double>;

    /**
     * @brief Context for the omitted Coulomb zero mode.
     *
     * No runtime data is needed because this kernel fixes the average potential
     * to zero. Charge neutrality is a system-level precondition.
     */
    struct zero_mode_context_type
    {
    };

    /**
     * @brief Construct a Coulomb kernel.
     * @param alpha Positive Gaussian splitting parameter in inverse-length units.
     * @pre ``alpha > 0``; checked by an assertion in debug builds.
     */
    explicit CoulombPotentialKernel(double alpha) noexcept : alpha_(alpha) { assert(alpha > 0.0); }

    /**
     * @brief Return the Gaussian splitting parameter.
     * @return Splitting parameter in inverse-length units.
     */
    [[nodiscard]] double alpha() const noexcept { return alpha_; }

    /**
     * @brief Evaluate ``erfc(alpha * r) / r``.
     * @param displacement Nonzero real-space displacement vector.
     * @return Scalar short-range Coulomb operator.
     * @pre The displacement norm is nonzero; checked in debug builds.
     */
    [[nodiscard]] real_space_operator_type real_space(
        const coordinate_type& displacement) const noexcept
    {
        const double radius_squared = squared_norm(displacement);
        assert(radius_squared > 0.0);
        const double radius = std::sqrt(radius_squared);

        real_space_operator_type result;
        result() = std::erfc(alpha_ * radius) / radius;
        return result;
    }

    /** @brief Short-range field operator derivative r_b dK/dr_a. */
    [[nodiscard]] real_space_operator_type real_space_strain(const coordinate_type& displacement,
                                                             std::size_t            row,
                                                             std::size_t column) const noexcept
    {
        assert(row < 3 && column < 3);
        const double radius_squared = squared_norm(displacement);
        assert(radius_squared > 0.0);
        const double radius       = std::sqrt(radius_squared);
        const double radial_force = std::erfc(alpha_ * radius) / (radius_squared * radius) +
                                    2.0 * alpha_ * std::numbers::inv_sqrtpi *
                                        std::exp(-alpha_ * alpha_ * radius_squared) /
                                        radius_squared;

        real_space_operator_type result;
        result() = -radial_force * displacement(row) * displacement(column);
        return result;
    }

    /**
     * @brief Evaluate the Fourier-transformed long-range Coulomb operator.
     * @param wavevector Nonzero reciprocal-space vector.
     * @return Scalar reciprocal-space operator, without the cell-volume factor.
     * @pre The wavevector norm is nonzero; use ``zero_mode`` for ``k = 0``.
     */
    [[nodiscard]] reciprocal_space_operator_type reciprocal_space(
        const coordinate_type& wavevector) const noexcept
    {
        const double wavevector_squared = squared_norm(wavevector);
        assert(wavevector_squared > 0.0);

        reciprocal_space_operator_type result;
        result() = 4.0 * std::numbers::pi *
                   std::exp(-wavevector_squared / (4.0 * alpha_ * alpha_)) / wavevector_squared;
        return result;
    }

    /** @brief Reciprocal field derivative -delta_ab K - k_a dK/dk_b; outer 1/V is supplied by the
     * plan. */
    [[nodiscard]] reciprocal_space_operator_type reciprocal_space_strain(
        const coordinate_type& wavevector, std::size_t row, std::size_t column) const noexcept
    {
        assert(row < 3 && column < 3);
        const double wavevector_squared = squared_norm(wavevector);
        assert(wavevector_squared > 0.0);
        const double operator_value = 4.0 * std::numbers::pi *
                                      std::exp(-wavevector_squared / (4.0 * alpha_ * alpha_)) /
                                      wavevector_squared;
        const double radial_log_derivative =
            -1.0 / (2.0 * alpha_ * alpha_) - 2.0 / wavevector_squared;

        reciprocal_space_operator_type result;
        result() = -(row == column ? operator_value : 0.0) -
                   operator_value * radial_log_derivative * wavevector(row) * wavevector(column);
        return result;
    }

    /**
     * @brief Evaluate the smooth long-range kernel at zero displacement.
     * @return ``2 * alpha / sqrt(pi)`` for subtraction of charge self interaction.
     */
    [[nodiscard]] self_operator_type self() const noexcept
    {
        self_operator_type result;
        result() = 2.0 * alpha_ * std::numbers::inv_sqrtpi;
        return result;
    }

    /// @brief Self operator is independent of the cell at fixed alpha.
    [[nodiscard]] self_operator_type self_strain(std::size_t row, std::size_t column) const noexcept
    {
        assert(row < 3 && column < 3);
        return {};
    }

    /**
     * @brief Return the omitted reciprocal zero-mode contribution.
     * @param context Empty context for the fixed-zero convention.
     * @return Zero scalar potential.
     */
    [[nodiscard]] result_type zero_mode(const zero_mode_context_type& context) const noexcept
    {
        static_cast<void>(context);
        return {};
    }

    /// @brief Zero-mode field derivative at fixed total source, including the volume response.
    [[nodiscard]] result_type zero_mode_strain(const zero_mode_context_type& context,
                                               std::size_t                   row,
                                               std::size_t                   column) const noexcept
    {
        assert(row < 3 && column < 3);
        static_cast<void>(context);
        return {};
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

    double alpha_;
};

static_assert(EwaldKernel<CoulombPotentialKernel>);

}  // namespace libewald
