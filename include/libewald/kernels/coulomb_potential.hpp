#pragma once

/**
 * @file kernels/coulomb_potential.hpp
 * @brief Ewald kernel for Coulomb interactions between scalar charges.
 */

#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/core/boundary.hpp>
#include <libewald/core/kernel.hpp>
#include <libewald/core/linear_operator.hpp>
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

    /// Scalar Coulomb kernels use the charge dipole as their slab moment.
    static constexpr std::size_t multipole_order  = 0;
    static constexpr std::size_t derivative_order = 0;

    /**
     * @brief Context for the omitted zero mode and optional slab correction.
     *
     * The periodic zero mode still fixes the average potential to zero.
     * ``total_dipole`` is consumed only when a slab boundary is selected;
     * charge neutrality remains a system-level precondition.
     */
    struct zero_mode_context_type
    {
        /// The C bridge historically allowed a null context for this kernel.
        static constexpr bool empty_context_allowed = true;
        Tensor<Real, 3>       total_dipole{};    ///< Total charge-distribution dipole.
        Real                  volume = Real{1};  ///< Retained for context compatibility.
        Real external_permittivity   = Real{1};  ///< Reserved for boundary extensions.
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
     * @brief Evaluate the short-range Coulomb potential of a charge.
     * @param r Nonzero real-space displacement vector.
     * @param source Scalar source charge.
     * @pre The displacement norm is nonzero; checked in debug builds.
     */
    template <class Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    evaluate_real_space(const coordinate_type& r, const Source& source) const noexcept
    {
        const Real radius_squared = squared_norm(r);
        assert(radius_squared > Real{0});
        const Real radius = std::sqrt(radius_squared);

        result_type result;
        result() = std::erfc(alpha_ * radius) / radius;
        result() *= source();
        return result;
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_reciprocal_space(
        const coordinate_type& wavevector) const noexcept
    {
        const Real wavevector_squared = squared_norm(wavevector);
        assert(wavevector_squared > Real{0});

        DenseReciprocalOperator<result_type, result_type> result;
        result.real() = Real{4} * std::numbers::pi_v<Real> *
                        std::exp(-wavevector_squared / (Real{4} * alpha_ * alpha_)) /
                        wavevector_squared;
        return result;
    }

    /** @brief Short-range field operator derivative r_b dK/dr_a. */
    template <class Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type
    evaluate_real_space_strain(const coordinate_type& displacement,
                               const Source&          source,
                               std::size_t            row,
                               std::size_t            column) const noexcept
    {
        assert(row < 3 && column < 3);
        const Real radius_squared = squared_norm(displacement);
        assert(radius_squared > Real{0});
        const Real radius       = std::sqrt(radius_squared);
        const Real radial_force = std::erfc(alpha_ * radius) / (radius_squared * radius) +
                                  Real{2} * alpha_ * std::numbers::inv_sqrtpi_v<Real> *
                                      std::exp(-alpha_ * alpha_ * radius_squared) / radius_squared;

        result_type result;
        result() = -radial_force * displacement(row) * displacement(column);
        result() *= source();
        return result;
    }

    /** @brief Reciprocal field derivative -delta_ab K - k_a dK/dk_b; outer 1/V is supplied by the
     * plan. */
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_reciprocal_space_strain(
        const coordinate_type& wavevector, std::size_t row, std::size_t column) const noexcept
    {
        assert(row < 3 && column < 3);
        const Real wavevector_squared = squared_norm(wavevector);
        assert(wavevector_squared > Real{0});
        const Real operator_value = Real{4} * std::numbers::pi_v<Real> *
                                    std::exp(-wavevector_squared / (Real{4} * alpha_ * alpha_)) /
                                    wavevector_squared;
        const Real radial_log_derivative =
            -Real{1} / (Real{2} * alpha_ * alpha_) - Real{2} / wavevector_squared;

        DenseReciprocalOperator<result_type, result_type> result;
        result.real() =
            -(row == column ? operator_value : Real{0}) -
            operator_value * radial_log_derivative * wavevector(row) * wavevector(column);
        return result;
    }

    /**
     * @brief Evaluate the smooth long-range kernel at zero displacement.
     * @return Prepared scalar map with coefficient ``2 * alpha / sqrt(pi)``.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_self() const noexcept
    {
        result_type result;
        result() = Real{2} * alpha_ * std::numbers::inv_sqrtpi_v<Real>;
        return DenseOperator<result_type, result_type>{result};
    }

    /// @brief Self operator is independent of the cell at fixed alpha.
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_self_strain(std::size_t row,
                                                                std::size_t column) const noexcept
    {
        assert(row < 3 && column < 3);
        return ZeroOperator<result_type>{};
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

    /**
     * @brief Yeh--Berkowitz-style slab correction for the scalar potential.
     *
     * The plan still evaluates the ordinary 3D periodic Ewald sum. This hook
     * adds the leading open-normal correction for a vacuum-separated slab;
     * it is not the exact mixed-space 2D Ewald solver.
     */
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr bool boundary_term_is_uniform() const noexcept
    {
        return false;
    }

    LIBEWALD_HOST_DEVICE void boundary_term(
        const zero_mode_context_type&                  context,
        const BoundaryGeometry<Real>&                  geometry,
        const coordinate_type&                         position,
        libewald::detail::kernel_output_t<result_type> output) const noexcept
    {
        result_type result;
        if (geometry.condition == BoundaryCondition::slab)
        {
            Real normal_dipole   = Real{0};
            Real normal_position = Real{0};
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                normal_dipole += context.total_dipole(axis) * geometry.normal(axis);
                normal_position += position(axis) * geometry.normal(axis);
            }
            result() = Real{4} * std::numbers::pi_v<Real> * normal_dipole * normal_position /
                       geometry.volume;
        }
        libewald::detail::write_kernel_output(output, result);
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
