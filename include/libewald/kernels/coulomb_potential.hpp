#pragma once

/**
 * @file kernels/coulomb_potential.hpp
 * @brief Ewald kernel for Coulomb interactions between scalar charges.
 */

#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/reciprocal_operator.hpp>
#include <libewald/core/tensor.hpp>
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
template <std::floating_point Real = double>
class CoulombPotentialKernel
{
   public:
    /// @brief Floating-point precision of this kernel.
    using scalar_type = Real;
    /// Three-dimensional displacement or reciprocal vector.
    using coordinate_type = Tensor<Real, 3>;
    /// Scalar point charge source.
    using source_type = Tensor<Real>;
    /// Scalar electrostatic potential.
    using result_type = Tensor<Real>;
    /// Scalar short-range interaction operator.
    using real_space_operator_type = Tensor<Real>;
    /// Scalar reciprocal-space interaction operator.
    using reciprocal_space_operator_type = Tensor<Real>;
    /// Scalar self-interaction operator.
    using self_operator_type = Tensor<Real>;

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
    explicit CoulombPotentialKernel(Real alpha) noexcept : alpha_(alpha)
    {
        assert(alpha > Real{0});
    }

    /**
     * @brief Return the Gaussian splitting parameter.
     * @return Splitting parameter in inverse-length units.
     */
    [[nodiscard]] Real alpha() const noexcept { return alpha_; }

    /**
     * @brief Evaluate ``erfc(alpha * r) / r``.
     * @param displacement Nonzero real-space displacement vector.
     * @param output Destination for scalar short-range Coulomb operator.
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
        const Real radius_squared = squared_norm(displacement);
        assert(radius_squared > Real{0});
        const Real radius = std::sqrt(radius_squared);

        real_space_operator_type result;
        result() = std::erfc(alpha_ * radius) / radius;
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
        const Real radius       = std::sqrt(radius_squared);
        const Real radial_force = std::erfc(alpha_ * radius) / (radius_squared * radius) +
                                  Real{2} * alpha_ * std::numbers::inv_sqrtpi_v<Real> *
                                      std::exp(-alpha_ * alpha_ * radius_squared) / radius_squared;

        real_space_operator_type result;
        result() = -radial_force * displacement(row) * displacement(column);
        libewald::detail::write_kernel_output(output, result);
    }

    /**
     * @brief Evaluate the Fourier-transformed long-range Coulomb operator.
     * @param wavevector Nonzero reciprocal-space vector.
     * @param output Destination for scalar reciprocal-space operator, without the cell-volume
     * factor.
     * @pre The wavevector norm is nonzero; use ``zero_mode`` for ``k = 0``.
     */
    LIBEWALD_HOST_DEVICE void reciprocal_space(
        const coordinate_type&                                            wavevector,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        const Real wavevector_squared = squared_norm(wavevector);
        assert(wavevector_squared > Real{0});

        reciprocal_space_operator_type result;
        result() = Real{4} * std::numbers::pi_v<Real> *
                   std::exp(-wavevector_squared / (Real{4} * alpha_ * alpha_)) / wavevector_squared;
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
        const Real operator_value = Real{4} * std::numbers::pi_v<Real> *
                                    std::exp(-wavevector_squared / (Real{4} * alpha_ * alpha_)) /
                                    wavevector_squared;
        const Real radial_log_derivative =
            -Real{1} / (Real{2} * alpha_ * alpha_) - Real{2} / wavevector_squared;

        reciprocal_space_operator_type result;
        result() = -(row == column ? operator_value : Real{0}) -
                   operator_value * radial_log_derivative * wavevector(row) * wavevector(column);
        libewald::detail::write_kernel_output(output, result);
    }

    /**
     * @brief Evaluate the smooth long-range kernel at zero displacement.
     * @param output Destination for ``2 * alpha / sqrt(pi)`` for subtraction of charge self
     * interaction.
     */
    LIBEWALD_HOST_DEVICE void self(
        libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        self_operator_type result;
        result() = Real{2} * alpha_ * std::numbers::inv_sqrtpi_v<Real>;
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
     * @brief Return the omitted reciprocal zero-mode contribution.
     * @param context Empty context for the fixed-zero convention.
     * @param position Target coordinate; ignored because the result is uniform.
     * @param output Destination for zero scalar potential.
     */
    LIBEWALD_HOST_DEVICE void zero_mode(
        const zero_mode_context_type&                  context,
        const coordinate_type&                         position,
        libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        static_cast<void>(position);
        static_cast<void>(context);
        libewald::detail::write_kernel_output(output, result_type{});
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
        static_cast<void>(context);
        libewald::detail::write_kernel_output(output, result_type{});
    }

    /// The zero mode and its strain response are independent of target position.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr bool zero_mode_is_uniform() const noexcept
    {
        return true;
    }

    /// Source extents; compile-time values exposed through the shared kernel interface.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto source_shape() const noexcept
    {
        return source_type::extents;
    }
    /// Result extents, including packing or wrapper axes where applicable.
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

    Real alpha_;
};

static_assert(EwaldKernel<CoulombPotentialKernel<>>);

}  // namespace libewald
