#pragma once

/**
 * @file dipole_dipole.hpp
 * @brief Ewald kernel for interactions between point dipoles.
 */

#include <cassert>
#include <cmath>
#include <cstddef>
#include <libewald/kernel.hpp>
#include <libewald/kernels/coulomb_field.hpp>
#include <libewald/tensor.hpp>
#include <numbers>

namespace libewald
{
/**
 * @brief Gaussian Ewald splitting of the dipole--dipole interaction kernel.
 *
 * The real-space operator is the Hessian of the screened Coulomb kernel. Its
 * final index contracts with the dipole source and produces the electric field.
 */
class DipoleDipoleKernel
{
   public:
    /// Three-dimensional displacement or reciprocal vector.
    using coordinate_type = Tensor<double, 3>;
    /// Cartesian point dipole source.
    using source_type = Tensor<double, 3>;
    /// Cartesian electric field result.
    using result_type = Tensor<double, 3>;
    /// Rank-two real-space interaction operator.
    using real_space_operator_type = detail::CartesianTensor<2>;
    /// Rank-two reciprocal-space interaction operator.
    using reciprocal_space_operator_type = detail::CartesianTensor<2>;
    /// Rank-two self-interaction operator.
    using self_operator_type = detail::CartesianTensor<2>;
    /// Boundary data for the uniform reciprocal zero mode.
    using zero_mode_context_type = CoulombFieldZeroModeContext;

    /**
     * @brief Construct a dipole--dipole kernel.
     * @param alpha Positive Gaussian splitting parameter in inverse-length units.
     */
    explicit DipoleDipoleKernel(double alpha) noexcept : alpha_(alpha) { assert(alpha > 0.0); }

    /// @brief Return the Gaussian splitting parameter.
    [[nodiscard]] double alpha() const noexcept { return alpha_; }

    /**
     * @brief Evaluate the Hessian of the short-range Coulomb kernel.
     * @param displacement Nonzero real-space displacement vector.
     * @return Rank-two dipole interaction operator.
     */
    [[nodiscard]] real_space_operator_type real_space(
        const coordinate_type& displacement) const noexcept
    {
        return detail::short_range_cartesian_derivative<2>(alpha_, displacement);
    }

    /**
     * @brief Evaluate the Fourier-transformed long-range dipole operator.
     * @param wavevector Nonzero reciprocal-space vector.
     * @return Rank-two reciprocal interaction operator.
     */
    [[nodiscard]] reciprocal_space_operator_type reciprocal_space(
        const coordinate_type& wavevector) const noexcept
    {
        double wavevector_squared = 0.0;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            wavevector_squared += wavevector(axis) * wavevector(axis);
        }
        assert(wavevector_squared > 0.0);
        const double magnitude = -4.0 * std::numbers::pi *
                                 std::exp(-wavevector_squared / (4.0 * alpha_ * alpha_)) /
                                 wavevector_squared;
        reciprocal_space_operator_type result;
        detail::fill_reciprocal_derivative<2>(result, wavevector, magnitude);
        return result;
    }

    /**
     * @brief Return the long-range self-interaction operator.
     * @return Rank-two self correction operator.
     */
    [[nodiscard]] self_operator_type self() const noexcept
    {
        return detail::long_range_derivative_at_origin<2>(alpha_);
    }

    /**
     * @brief Evaluate the boundary-dependent reciprocal zero mode.
     * @param context Total dipole and exterior boundary conditions.
     * @return Uniform electric field contribution.
     */
    [[nodiscard]] result_type zero_mode(const zero_mode_context_type& context) const noexcept
    {
        assert(context.volume > 0.0);
        assert(context.external_permittivity >= 1.0);
        const double prefactor = -4.0 * std::numbers::pi /
                                 ((2.0 * context.external_permittivity + 1.0) * context.volume);
        result_type  result;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            result(axis) = prefactor * context.total_dipole(axis);
        }
        return result;
    }

   private:
    double alpha_;
};

static_assert(EwaldKernel<DipoleDipoleKernel>);

}  // namespace libewald
