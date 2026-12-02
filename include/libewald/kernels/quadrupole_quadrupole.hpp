#pragma once

/**
 * @file quadrupole_quadrupole.hpp
 * @brief Ewald kernel for interactions between Cartesian quadrupoles.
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
 * @brief Gaussian Ewald splitting of the quadrupole--quadrupole kernel.
 *
 * The rank-four operator is the fourth Cartesian derivative
 *
 * @f[
 *   T_{ijkl}(\mathbf r) =
 *     \partial_i\partial_j\partial_k\partial_l\frac{1}{r}.
 * @f]
 *
 * Contracting the last two indices with a Cartesian quadrupole produces a
 * rank-two field gradient. This class represents the raw derivative tensor;
 * convention-dependent physical quadrupole prefactors belong to the caller.
 */
class QuadrupoleQuadrupoleKernel
{
   public:
    /// Three-dimensional displacement or reciprocal vector.
    using coordinate_type = Tensor<double, 3>;
    /// Cartesian rank-two quadrupole source.
    using source_type = Tensor<double, 3, 3>;
    /// Cartesian rank-two field-gradient result.
    using result_type = Tensor<double, 3, 3>;
    /// Rank-four short-range interaction operator.
    using real_space_operator_type = Tensor<double, 3, 3, 3, 3>;
    /// Rank-four reciprocal-space interaction operator.
    using reciprocal_space_operator_type = Tensor<double, 3, 3, 3, 3>;
    /// Rank-four self-interaction operator.
    using self_operator_type = Tensor<double, 3, 3, 3, 3>;

    /** @brief Empty context for the vanishing reciprocal zero mode. */
    struct zero_mode_context_type
    {
    };

    /**
     * @brief Construct a quadrupole--quadrupole kernel.
     * @param alpha Positive Gaussian splitting parameter in inverse-length units.
     */
    explicit QuadrupoleQuadrupoleKernel(double alpha) noexcept : alpha_(alpha)
    {
        assert(alpha > 0.0);
    }

    /// @brief Return the Gaussian splitting parameter.
    [[nodiscard]] double alpha() const noexcept { return alpha_; }

    /**
     * @brief Evaluate the fourth derivative of ``erfc(alpha * r) / r``.
     * @param displacement Nonzero real-space displacement vector.
     * @return Rank-four short-range quadrupole operator.
     */
    [[nodiscard]] real_space_operator_type real_space(
        const coordinate_type& displacement) const noexcept
    {
        const double radius_squared = squared_norm(displacement);
        assert(radius_squared > 0.0);

        const double radius                 = std::sqrt(radius_squared);
        const double inverse_radius_squared = 1.0 / radius_squared;
        const double inverse_radius         = 1.0 / radius;
        const double inverse_radius_fourth  = inverse_radius_squared * inverse_radius_squared;
        const double inverse_radius_sixth   = inverse_radius_fourth * inverse_radius_squared;
        const double inverse_radius_eighth  = inverse_radius_fourth * inverse_radius_fourth;
        const double screened               = std::erfc(alpha_ * radius);
        const double alpha_squared          = alpha_ * alpha_;
        const double gaussian_prefactor =
            2.0 * alpha_ * std::numbers::inv_sqrtpi * std::exp(-alpha_squared * radius_squared);

        // For a radial function g(r^2), the fourth derivative has the form
        // A r_i r_j r_k r_l + B sym(delta_ij r_k r_l) + C sym(delta_ij delta_kl).
        const double coefficient_c =
            3.0 * screened * inverse_radius_fourth * inverse_radius +
            gaussian_prefactor *
                (3.0 * inverse_radius_fourth + 2.0 * alpha_squared * inverse_radius_squared);
        const double coefficient_b =
            -15.0 * screened * inverse_radius_sixth * inverse_radius -
            gaussian_prefactor *
                (15.0 * inverse_radius_sixth + 10.0 * alpha_squared * inverse_radius_fourth +
                 4.0 * alpha_squared * alpha_squared * inverse_radius_squared);
        const double coefficient_a =
            105.0 * screened * inverse_radius_eighth * inverse_radius +
            gaussian_prefactor *
                (105.0 * inverse_radius_eighth + 70.0 * alpha_squared * inverse_radius_sixth +
                 28.0 * alpha_squared * alpha_squared * inverse_radius_fourth +
                 8.0 * alpha_squared * alpha_squared * alpha_squared * inverse_radius_squared);

        real_space_operator_type result;
        for (std::size_t i = 0; i < 3; ++i)
        {
            for (std::size_t j = 0; j < 3; ++j)
            {
                for (std::size_t k = 0; k < 3; ++k)
                {
                    for (std::size_t l = 0; l < 3; ++l)
                    {
                        const double delta_vector =
                            delta(i, j) * displacement(k) * displacement(l) +
                            delta(i, k) * displacement(j) * displacement(l) +
                            delta(i, l) * displacement(j) * displacement(k) +
                            delta(j, k) * displacement(i) * displacement(l) +
                            delta(j, l) * displacement(i) * displacement(k) +
                            delta(k, l) * displacement(i) * displacement(j);
                        const double delta_delta = delta(i, j) * delta(k, l) +
                                                   delta(i, k) * delta(j, l) +
                                                   delta(i, l) * delta(j, k);
                        result(i, j, k, l) = coefficient_a * displacement(i) * displacement(j) *
                                                 displacement(k) * displacement(l) +
                                             coefficient_b * delta_vector +
                                             coefficient_c * delta_delta;
                    }
                }
            }
        }
        return result;
    }

    /**
     * @brief Evaluate the Fourier-transformed fourth long-range derivative.
     * @param wavevector Nonzero reciprocal-space vector.
     * @return Rank-four reciprocal operator, without the cell-volume factor.
     */
    [[nodiscard]] reciprocal_space_operator_type reciprocal_space(
        const coordinate_type& wavevector) const noexcept
    {
        const double wavevector_squared = squared_norm(wavevector);
        assert(wavevector_squared > 0.0);
        const double prefactor = 4.0 * std::numbers::pi *
                                 std::exp(-wavevector_squared / (4.0 * alpha_ * alpha_)) /
                                 wavevector_squared;

        reciprocal_space_operator_type result;
        for (std::size_t i = 0; i < 3; ++i)
        {
            for (std::size_t j = 0; j < 3; ++j)
            {
                for (std::size_t k = 0; k < 3; ++k)
                {
                    for (std::size_t l = 0; l < 3; ++l)
                    {
                        result(i, j, k, l) = prefactor * wavevector(i) * wavevector(j) *
                                             wavevector(k) * wavevector(l);
                    }
                }
            }
        }
        return result;
    }

    /**
     * @brief Evaluate the fourth long-range derivative at zero displacement.
     * @return ``8 * alpha^5 / (5 * sqrt(pi))`` times the isotropic rank-four tensor.
     */
    [[nodiscard]] self_operator_type self() const noexcept
    {
        const double coefficient =
            8.0 * alpha_ * alpha_ * alpha_ * alpha_ * alpha_ * std::numbers::inv_sqrtpi / 5.0;
        self_operator_type result;
        for (std::size_t i = 0; i < 3; ++i)
        {
            for (std::size_t j = 0; j < 3; ++j)
            {
                for (std::size_t k = 0; k < 3; ++k)
                {
                    for (std::size_t l = 0; l < 3; ++l)
                    {
                        result(i, j, k, l) =
                            coefficient * (delta(i, j) * delta(k, l) + delta(i, k) * delta(j, l) +
                                           delta(i, l) * delta(j, k));
                    }
                }
            }
        }
        return result;
    }

    /**
     * @brief Return the vanishing reciprocal zero-mode contribution.
     * @param context Empty context.
     * @return Zero rank-two tensor.
     */
    [[nodiscard]] result_type zero_mode(const zero_mode_context_type& context) const noexcept
    {
        static_cast<void>(context);
        return {};
    }

   private:
    [[nodiscard]] static constexpr double delta(std::size_t left, std::size_t right) noexcept
    {
        return left == right ? 1.0 : 0.0;
    }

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

static_assert(EwaldKernel<QuadrupoleQuadrupoleKernel>);

}  // namespace libewald
