#pragma once

/**
 * @file dipole_dipole.hpp
 * @brief Ewald kernel for interactions between point dipoles.
 */

#include <cassert>
#include <cmath>
#include <cstddef>
#include <libewald/kernel.hpp>
#include <libewald/tensor.hpp>
#include <limits>
#include <numbers>

namespace libewald
{

/**
 * @brief Gaussian Ewald splitting of the dipole--dipole field kernel.
 *
 * This class uses the convention
 *
 * @f[
 *   T_{ij}(\mathbf r) = \partial_i\partial_j\frac{1}{r}
 *     = \frac{3r_i r_j}{r^5} - \frac{\delta_{ij}}{r^3},
 * @f]
 *
 * so applying the operator to a dipole produces its electric field. The
 * real-space operator is the Hessian of ``erfc(alpha * r) / r`` and the
 * reciprocal operator is the Fourier transform of the Hessian of
 * ``erf(alpha * r) / r``.
 */
class DipoleDipoleKernel
{
   public:
    /// Three-dimensional displacement or reciprocal vector.
    using coordinate_type = Tensor<double, 3>;
    /// Cartesian point dipole.
    using source_type = Tensor<double, 3>;
    /// Cartesian electric field.
    using result_type = Tensor<double, 3>;
    /// Real symmetric short-range field operator.
    using real_space_operator_type = Tensor<double, 3, 3>;
    /// Real symmetric reciprocal-space field operator.
    using reciprocal_space_operator_type = Tensor<double, 3, 3>;
    /// Real symmetric self-interaction operator.
    using self_operator_type = Tensor<double, 3, 3>;

    /**
     * @brief Global information needed for the spherical-boundary zero mode.
     *
     * ``external_permittivity`` is the relative permittivity outside the
     * spherical summation region. Its default value represents conducting
     * (tin-foil) boundaries and gives zero contribution. Use ``1`` for vacuum.
     */
    struct zero_mode_context_type
    {
        source_type total_dipole;  ///< Sum of all dipoles in the periodic cell.
        double      volume = 1.0;  ///< Positive periodic-cell volume.
        double      external_permittivity =
            std::numeric_limits<double>::infinity();  ///< Relative exterior permittivity.
    };

    /**
     * @brief Construct a dipole--dipole kernel.
     * @param alpha Positive Gaussian splitting parameter in inverse-length units.
     * @pre ``alpha > 0``; checked by an assertion in debug builds.
     */
    explicit DipoleDipoleKernel(double alpha) noexcept : alpha_(alpha) { assert(alpha > 0.0); }

    /**
     * @brief Return the Gaussian splitting parameter.
     * @return Splitting parameter in inverse-length units.
     */
    [[nodiscard]] double alpha() const noexcept { return alpha_; }

    /**
     * @brief Evaluate the Hessian of ``erfc(alpha * r) / r``.
     * @param displacement Nonzero real-space displacement vector.
     * @return Rank-two short-range dipole field operator.
     * @pre The displacement norm is nonzero; checked in debug builds.
     */
    [[nodiscard]] real_space_operator_type real_space(
        const coordinate_type& displacement) const noexcept
    {
        const double radius_squared = squared_norm(displacement);
        assert(radius_squared > 0.0);

        const double radius                 = std::sqrt(radius_squared);
        const double inverse_radius         = 1.0 / radius;
        const double inverse_radius_squared = 1.0 / radius_squared;
        const double inverse_radius_cubed   = inverse_radius * inverse_radius_squared;
        const double inverse_radius_fourth  = inverse_radius_squared * inverse_radius_squared;
        const double inverse_radius_fifth   = inverse_radius_cubed * inverse_radius_squared;
        const double screened               = std::erfc(alpha_ * radius);
        const double gaussian               = std::exp(-alpha_ * alpha_ * radius_squared);
        const double gaussian_prefactor     = 2.0 * alpha_ * std::numbers::inv_sqrtpi * gaussian;

        const double isotropic =
            screened * inverse_radius_cubed + gaussian_prefactor * inverse_radius_squared;
        const double anisotropic =
            3.0 * screened * inverse_radius_fifth +
            gaussian_prefactor *
                (3.0 * inverse_radius_fourth + 2.0 * alpha_ * alpha_ * inverse_radius_squared);

        real_space_operator_type result;
        for (std::size_t row = 0; row < coordinate_type::size; ++row)
        {
            for (std::size_t column = 0; column < coordinate_type::size; ++column)
            {
                result(row, column) = anisotropic * displacement(row) * displacement(column);
                if (row == column)
                {
                    result(row, column) -= isotropic;
                }
            }
        }
        return result;
    }

    /**
     * @brief Evaluate the Fourier-transformed long-range dipole field operator.
     * @param wavevector Nonzero reciprocal-space vector.
     * @return Rank-two reciprocal operator, without the cell-volume factor.
     * @pre The wavevector norm is nonzero; use ``zero_mode`` for ``k = 0``.
     */
    [[nodiscard]] reciprocal_space_operator_type reciprocal_space(
        const coordinate_type& wavevector) const noexcept
    {
        const double wavevector_squared = squared_norm(wavevector);
        assert(wavevector_squared > 0.0);
        const double prefactor = -4.0 * std::numbers::pi *
                                 std::exp(-wavevector_squared / (4.0 * alpha_ * alpha_)) /
                                 wavevector_squared;

        reciprocal_space_operator_type result;
        for (std::size_t row = 0; row < coordinate_type::size; ++row)
        {
            for (std::size_t column = 0; column < coordinate_type::size; ++column)
            {
                result(row, column) = prefactor * wavevector(row) * wavevector(column);
            }
        }
        return result;
    }

    /**
     * @brief Evaluate the smooth long-range Hessian at zero displacement.
     * @return ``-4 * alpha^3 / (3 * sqrt(pi))`` times the identity tensor.
     */
    [[nodiscard]] self_operator_type self() const noexcept
    {
        self_operator_type result;
        const double diagonal = -4.0 * alpha_ * alpha_ * alpha_ * std::numbers::inv_sqrtpi / 3.0;
        for (std::size_t axis = 0; axis < coordinate_type::size; ++axis)
        {
            result(axis, axis) = diagonal;
        }
        return result;
    }

    /**
     * @brief Evaluate the spherical-boundary reciprocal zero mode.
     * @param context Total dipole, cell volume, and exterior relative permittivity.
     * @return Uniform zero-mode electric field.
     * @pre The volume is positive and the exterior permittivity is at least one;
     * checked by assertions in debug builds.
     *
     * The returned field is
     *
     * @f[
     *   \mathbf E_0 = -\frac{4\pi}{(2\epsilon_\mathrm{out}+1)V}\mathbf M.
     * @f]
     */
    [[nodiscard]] result_type zero_mode(const zero_mode_context_type& context) const noexcept
    {
        assert(context.volume > 0.0);
        assert(context.external_permittivity >= 1.0);
        const double prefactor = -4.0 * std::numbers::pi /
                                 ((2.0 * context.external_permittivity + 1.0) * context.volume);

        result_type result;
        for (std::size_t axis = 0; axis < coordinate_type::size; ++axis)
        {
            result(axis) = prefactor * context.total_dipole(axis);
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

    double alpha_;
};

static_assert(EwaldKernel<DipoleDipoleKernel>);

}  // namespace libewald
