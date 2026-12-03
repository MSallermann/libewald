#pragma once

/**
 * @file multipole.hpp
 * @brief Ewald kernels for Cartesian multipoles and their field derivatives.
 */

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <libewald/kernel.hpp>
#include <libewald/tensor.hpp>
#include <limits>
#include <numbers>
#include <type_traits>
#include <utility>

namespace libewald
{
/**
 * @brief Boundary data for the conditionally convergent Coulomb field.
 *
 * The same context is used by scalar-charge fields and explicit dipole fields:
 * in both cases ``total_dipole`` is the first moment that determines the
 * boundary-dependent uniform field. Multipoles of higher rank and spatial
 * derivatives have a vanishing zero mode, but retain this context type so one
 * generic kernel can represent all of them.
 */
struct MultipoleZeroModeContext
{
    Tensor<double, 3> total_dipole;  ///< Dipole moment of the source distribution.
    double            volume = 1.0;  ///< Positive periodic-cell volume.
    double            external_permittivity =
        std::numeric_limits<double>::infinity();  ///< Relative exterior permittivity.
};

/** @brief Sign convention used by a multipole interaction operator. */
enum class MultipoleKernelConvention
{
    physical_field,  ///< Include the electric-field sign for the source rank.
    raw_derivative   ///< Represent the unsigned Cartesian derivative tensor.
};

namespace detail
{
template <std::size_t... Axes>
auto cartesian_tensor_type(std::index_sequence<Axes...>)
    -> Tensor<double, (static_cast<void>(Axes), std::size_t{3})...>;

/// @brief Rank-``Rank`` Cartesian tensor with extent three on every axis.
template <std::size_t Rank>
using CartesianTensor = decltype(cartesian_tensor_type(std::make_index_sequence<Rank>{}));

template <std::size_t Rank>
[[nodiscard]] std::array<std::size_t, Rank> cartesian_indices(std::size_t linear_index) noexcept
{
    std::array<std::size_t, Rank> indices{};
    for (std::size_t axis = Rank; axis > 0; --axis)
    {
        indices[axis - 1] = linear_index % 3;
        linear_index /= 3;
    }
    return indices;
}

/**
 * @brief Derivatives with respect to ``s = r^2`` of ``erfc(alpha*r) / r``.
 *
 * The upper incomplete-gamma recurrence evaluates all orders without symbolic
 * formulas specific to one Cartesian derivative rank.
 */
template <std::size_t MaximumOrder>
[[nodiscard]] std::array<double, MaximumOrder + 1> short_range_radial_derivatives(
    double alpha, double radius_squared) noexcept
{
    const double radius       = std::sqrt(radius_squared);
    const double scaled       = alpha * radius;
    const double scaled_sq    = scaled * scaled;
    const double gaussian     = std::exp(-scaled_sq);
    const double screened     = std::erfc(scaled);
    double       gamma_upper  = screened / std::numbers::inv_sqrtpi;
    double       scaled_power = scaled;
    double       radius_power = radius;

    std::array<double, MaximumOrder + 1> derivatives{};
    derivatives[0] = screened / radius;
    for (std::size_t order = 1; order <= MaximumOrder; ++order)
    {
        gamma_upper = (static_cast<double>(order) - 0.5) * gamma_upper + scaled_power * gaussian;
        radius_power *= radius_squared;
        const double sign  = order % 2 == 0 ? 1.0 : -1.0;
        derivatives[order] = sign * gamma_upper * std::numbers::inv_sqrtpi / radius_power;
        scaled_power *= scaled_sq;
    }
    return derivatives;
}

/**
 * @brief Sum one Cartesian component of a derivative of a radial function.
 *
 * Write the radial function as ``f(s)``, where ``s = r^2``. Repeated Cartesian
 * differentiation produces terms associated with partial pairings of the
 * derivative indices. A paired ``(i, j)`` contributes a Kronecker delta
 * ``delta_ij``; an unpaired ``i`` contributes a coordinate ``r_i``. For a
 * rank-``n`` derivative with ``p`` pairs, the complete term is
 *
 * @f[
 *   2^{n-p} f^{(n-p)}(s)
 *   \prod_{i\,\text{unpaired}} r_i
 *   \prod_{(i,j)\,\text{paired}} \delta_{ij}.
 * @f]
 *
 * For example, the two possible pairing patterns at rank two give
 *
 * @f[
 *   \partial_i\partial_j f(r^2)
 *   = 4 r_i r_j f''(r^2) + 2\delta_{ij}f'(r^2).
 * @f]
 *
 * ``indices`` identifies the Cartesian component being evaluated: for
 * example, ``{0, 0, 1}`` denotes the ``xxy`` component. The recursion fixes
 * the first unused derivative index and either leaves it unpaired or pairs it
 * with each compatible remaining index. ``used``, ``pair_count``, and
 * ``unpaired_product`` carry the state of the partially constructed pattern.
 */
template <std::size_t Rank>
[[nodiscard]] double sum_radial_derivative_pairings(
    const std::array<std::size_t, Rank>& indices,
    const Tensor<double, 3>&             displacement,
    const std::array<double, Rank + 1>&  radial_derivatives,
    std::array<bool, Rank>&              used,
    std::size_t                          pair_count,
    double                               unpaired_product) noexcept
{
    std::size_t first = 0;
    while (first < Rank && used[first])
    {
        ++first;
    }
    if (first == Rank)
    {
        const std::size_t radial_order = Rank - pair_count;
        return std::ldexp(radial_derivatives[radial_order], static_cast<int>(radial_order)) *
               unpaired_product;
    }

    used[first] = true;
    // Leave this index unpaired, which contributes the corresponding r_i.
    double result = sum_radial_derivative_pairings(indices,
                                                   displacement,
                                                   radial_derivatives,
                                                   used,
                                                   pair_count,
                                                   unpaired_product * displacement(indices[first]));
    for (std::size_t second = first + 1; second < Rank; ++second)
    {
        // A pair contributes delta_ij, so it is nonzero only for equal axes.
        if (!used[second] && indices[first] == indices[second])
        {
            used[second] = true;
            result += sum_radial_derivative_pairings(
                indices, displacement, radial_derivatives, used, pair_count + 1, unpaired_product);
            used[second] = false;
        }
    }
    used[first] = false;
    return result;
}

template <std::size_t Rank>
[[nodiscard]] CartesianTensor<Rank> short_range_cartesian_derivative(
    double alpha, const Tensor<double, 3>& displacement) noexcept
{
    double radius_squared = 0.0;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        radius_squared += displacement(axis) * displacement(axis);
    }
    assert(radius_squared > 0.0);

    const auto radial_derivatives = short_range_radial_derivatives<Rank>(alpha, radius_squared);
    CartesianTensor<Rank> result;
    for (std::size_t component = 0; component < result.size; ++component)
    {
        const auto             indices = cartesian_indices<Rank>(component);
        std::array<bool, Rank> used{};
        result.data()[component] =
            sum_radial_derivative_pairings(indices, displacement, radial_derivatives, used, 0, 1.0);
    }
    return result;
}

/**
 * @brief Count the complete Kronecker-delta pairings for one tensor component.
 *
 * At zero displacement, every radial-derivative term containing an unpaired
 * coordinate ``r_i`` vanishes. An even-rank isotropic derivative therefore
 * contains only complete pairings. At rank four these are
 *
 * @f[
 *   \delta_{ij}\delta_{kl} + \delta_{ik}\delta_{jl}
 *   + \delta_{il}\delta_{jk}.
 * @f]
 *
 * This helper counts how many such products are nonzero for the Cartesian
 * component described by ``indices``. Pairing unequal axes is omitted because
 * its Kronecker delta is zero.
 */
template <std::size_t Rank>
[[nodiscard]] double count_complete_delta_pairings(const std::array<std::size_t, Rank>& indices,
                                                   std::array<bool, Rank>& used) noexcept
{
    std::size_t first = 0;
    while (first < Rank && used[first])
    {
        ++first;
    }
    if (first == Rank)
    {
        return 1.0;
    }

    used[first]   = true;
    double result = 0.0;
    for (std::size_t second = first + 1; second < Rank; ++second)
    {
        if (!used[second] && indices[first] == indices[second])
        {
            used[second] = true;
            result += count_complete_delta_pairings(indices, used);
            used[second] = false;
        }
    }
    used[first] = false;
    return result;
}

template <std::size_t Rank>
[[nodiscard]] CartesianTensor<Rank> long_range_derivative_at_origin(double alpha) noexcept
{
    CartesianTensor<Rank> result;
    if constexpr (Rank % 2 != 0)
    {
        return result;
    }

    constexpr std::size_t pair_count  = Rank / 2;
    double                alpha_power = 1.0;
    for (std::size_t power = 0; power < Rank + 1; ++power)
    {
        alpha_power *= alpha;
    }
    const double sign        = pair_count % 2 == 0 ? 1.0 : -1.0;
    const double coefficient = sign * std::ldexp(2.0, static_cast<int>(pair_count)) * alpha_power *
                               std::numbers::inv_sqrtpi / static_cast<double>(Rank + 1);

    for (std::size_t component = 0; component < result.size; ++component)
    {
        const auto             indices = cartesian_indices<Rank>(component);
        std::array<bool, Rank> used{};
        result.data()[component] = coefficient * count_complete_delta_pairings(indices, used);
    }
    return result;
}

template <std::size_t Rank>
void fill_reciprocal_derivative(CartesianTensor<Rank>&   result,
                                const Tensor<double, 3>& wavevector,
                                double                   prefactor) noexcept
{
    for (std::size_t component = 0; component < result.size; ++component)
    {
        const auto indices = cartesian_indices<Rank>(component);
        double     value   = prefactor;
        for (const std::size_t axis : indices)
        {
            value *= wavevector(axis);
        }
        result.data()[component] = value;
    }
}
}  // namespace detail

/**
 * @brief Gaussian Ewald kernel for a Cartesian multipole and its derivatives.
 * @tparam MultipoleOrder Rank of each source multipole.
 * @tparam DerivativeOrder Number of spatial derivatives applied to the field.
 * @tparam Convention Sign convention for the source multipole coupling.
 *
 * The kernel evaluates
 *
 * @f[
 *   T_{a_0\ldots a_m b_0\ldots b_l}(\mathbf r)
 *   = C_l\partial_{a_0}\cdots\partial_{a_m}
 *     \partial_{b_0}\cdots\partial_{b_l}\frac{1}{r},
 * @f]
 *
 * where ``l = MultipoleOrder``, ``m = DerivativeOrder``, and ``C_l`` is the
 * source-rank electric-field sign for ``physical_field`` or one for
 * ``raw_derivative``. The leading axes produce the requested field (or field
 * derivative), and the trailing axes contract with the source multipole.
 *
 * ``MultipoleOrder == 0`` gives a scalar-charge Coulomb field. ``MultipoleOrder
 * == 1`` gives the field of point dipoles. Higher source ranks use the same
 * derivative and contraction machinery. All result and source axes have
 * compile-time extent three.
 *
 * Odd total derivative ranks have purely imaginary reciprocal operators. They
 * use ``SplitComplexOperator`` while even ranks retain the cheaper real-tensor
 * representation.
 */
template <std::size_t               MultipoleOrder,
          std::size_t               DerivativeOrder = 0,
          MultipoleKernelConvention Convention      = MultipoleKernelConvention::physical_field>
class MultipoleKernel
{
    static constexpr std::size_t operator_rank = MultipoleOrder + DerivativeOrder + 1;
    using operator_tensor_type                 = detail::CartesianTensor<operator_rank>;

   public:
    /// Rank of each source multipole.
    static constexpr std::size_t multipole_order = MultipoleOrder;
    /// Number of spatial derivatives of the electric field.
    static constexpr std::size_t derivative_order = DerivativeOrder;
    /// Three-dimensional displacement or reciprocal vector.
    using coordinate_type = Tensor<double, 3>;
    /// Cartesian point multipole source.
    using source_type = detail::CartesianTensor<MultipoleOrder>;
    /// Electric field tensor with rank ``DerivativeOrder + 1``.
    using result_type = detail::CartesianTensor<DerivativeOrder + 1>;
    /// Short-range derivative operator with rank ``DerivativeOrder + 1``.
    using real_space_operator_type = operator_tensor_type;
    /// Real operator for even rank; split-complex operator for odd rank.
    using reciprocal_space_operator_type =
        std::conditional_t<operator_rank % 2 == 0,
                           operator_tensor_type,
                           SplitComplexOperator<operator_tensor_type, false, true>>;
    /// Smooth long-range derivative at zero displacement.
    using self_operator_type = operator_tensor_type;
    /// Boundary data for the uniform field zero mode.
    using zero_mode_context_type = MultipoleZeroModeContext;

    /**
     * @brief Construct a Cartesian multipole kernel.
     * @param alpha Positive Gaussian splitting parameter in inverse-length units.
     */
    explicit MultipoleKernel(double alpha) noexcept : alpha_(alpha) { assert(alpha > 0.0); }

    /// @brief Return the Gaussian splitting parameter.
    [[nodiscard]] double alpha() const noexcept { return alpha_; }

    /**
     * @brief Evaluate the requested derivative of ``erfc(alpha*r) / r``.
     * @param displacement Nonzero real-space displacement vector.
     * @return Rank-``DerivativeOrder + 1`` short-range operator.
     */
    [[nodiscard]] real_space_operator_type real_space(
        const coordinate_type& displacement) const noexcept
    {
        auto result = detail::short_range_cartesian_derivative<operator_rank>(alpha_, displacement);
        constexpr double sign = Convention == MultipoleKernelConvention::raw_derivative
                                    ? 1.0
                                    : (MultipoleOrder % 2 == 0 ? -1.0 : 1.0);
        for (std::size_t component = 0; component < result.size; ++component)
            result.data()[component] *= sign;
        return result;
    }

    /**
     * @brief Short-range field operator derivative under r' = (I + epsilon) r.
     *
     * The additional Cartesian derivative is contracted with r_column.
     * Source components and alpha stay fixed; no energy contraction is involved.
     */
    [[nodiscard]] real_space_operator_type real_space_strain(const coordinate_type& displacement,
                                                             std::size_t            row,
                                                             std::size_t column) const noexcept
    {
        assert(row < 3 && column < 3);
        const auto gradient =
            detail::short_range_cartesian_derivative<operator_rank + 1>(alpha_, displacement);
        constexpr double         sign = Convention == MultipoleKernelConvention::raw_derivative
                                            ? 1.0
                                            : (MultipoleOrder % 2 == 0 ? -1.0 : 1.0);
        real_space_operator_type result;
        for (std::size_t component = 0; component < result.size; ++component)
            result.data()[component] =
                sign * gradient.data()[component * 3 + row] * displacement(column);
        return result;
    }

    /**
     * @brief Evaluate the Fourier-transformed long-range derivative operator.
     * @param wavevector Nonzero reciprocal-space vector.
     * @return Real or split-complex reciprocal operator without the volume factor.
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

        const double          magnitude = 4.0 * std::numbers::pi *
                                          std::exp(-wavevector_squared / (4.0 * alpha_ * alpha_)) /
                                          wavevector_squared;
        constexpr std::size_t phase     = operator_rank % 4;
        constexpr double      source_sign = Convention == MultipoleKernelConvention::raw_derivative
                                                ? 1.0
                                                : (MultipoleOrder % 2 == 0 ? -1.0 : 1.0);
        if constexpr (operator_rank % 2 == 0)
        {
            reciprocal_space_operator_type result;
            constexpr double               derivative_sign = phase == 0 ? 1.0 : -1.0;
            detail::fill_reciprocal_derivative<operator_rank>(
                result, wavevector, source_sign * derivative_sign * magnitude);
            return result;
        }
        else
        {
            reciprocal_space_operator_type result;
            constexpr double               derivative_sign = phase == 1 ? 1.0 : -1.0;
            detail::fill_reciprocal_derivative<operator_rank>(
                result.imaginary, wavevector, source_sign * derivative_sign * magnitude);
            return result;
        }
    }

    /**
     * @brief Return one reciprocal-space operator for a cell-strain component.
     *
     * Returns ``-delta_ab K - k_a dK/dk_b``. The evaluator supplies
     * the outer 1/V factor. Reciprocal vectors transform as
     * ``k -> (I - epsilon^T) k`` under ``A -> (I + epsilon) A``.
     *
     * @param wavevector Nonzero reciprocal-space vector.
     * @param row Row of the cell-strain component.
     * @param column Column of the cell-strain component.
     */
    [[nodiscard]] reciprocal_space_operator_type reciprocal_space_strain(
        const coordinate_type& wavevector, std::size_t row, std::size_t column) const noexcept
    {
        assert(row < 3);
        assert(column < 3);
        double wavevector_squared = 0.0;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            wavevector_squared += wavevector(axis) * wavevector(axis);
        }
        assert(wavevector_squared > 0.0);

        const double          magnitude = 4.0 * std::numbers::pi *
                                          std::exp(-wavevector_squared / (4.0 * alpha_ * alpha_)) /
                                          wavevector_squared;
        constexpr std::size_t phase     = operator_rank % 4;
        constexpr double      source_sign = Convention == MultipoleKernelConvention::raw_derivative
                                                ? 1.0
                                                : (MultipoleOrder % 2 == 0 ? -1.0 : 1.0);
        constexpr double      derivative_sign = phase == 0 || phase == 1 ? 1.0 : -1.0;
        const double          coefficient     = source_sign * derivative_sign * magnitude;
        const double          radial_log_derivative =
            -1.0 / (2.0 * alpha_ * alpha_) - 2.0 / wavevector_squared;

        if constexpr (operator_rank % 2 == 0)
        {
            reciprocal_space_operator_type result;
            for (std::size_t component = 0; component < result.size; ++component)
            {
                const auto indices = detail::cartesian_indices<operator_rank>(component);
                double     product = 1.0;
                for (const std::size_t axis : indices)
                {
                    product *= wavevector(axis);
                }

                double derivative_product = 0.0;
                for (std::size_t differentiated = 0; differentiated < operator_rank;
                     ++differentiated)
                {
                    if (indices[differentiated] != column)
                    {
                        continue;
                    }
                    double term = 1.0;
                    for (std::size_t factor = 0; factor < operator_rank; ++factor)
                    {
                        if (factor != differentiated)
                        {
                            term *= wavevector(indices[factor]);
                        }
                    }
                    derivative_product += term;
                }

                const double base = coefficient * product;
                result.data()[component] =
                    -(row == column ? base : 0.0) -
                    wavevector(row) * (base * radial_log_derivative * wavevector(column) +
                                       coefficient * derivative_product);
            }
            return result;
        }
        else
        {
            reciprocal_space_operator_type result;
            for (std::size_t component = 0; component < result.imaginary.size; ++component)
            {
                const auto indices = detail::cartesian_indices<operator_rank>(component);
                double     product = 1.0;
                for (const std::size_t axis : indices)
                {
                    product *= wavevector(axis);
                }

                double derivative_product = 0.0;
                for (std::size_t differentiated = 0; differentiated < operator_rank;
                     ++differentiated)
                {
                    if (indices[differentiated] != column)
                    {
                        continue;
                    }
                    double term = 1.0;
                    for (std::size_t factor = 0; factor < operator_rank; ++factor)
                    {
                        if (factor != differentiated)
                        {
                            term *= wavevector(indices[factor]);
                        }
                    }
                    derivative_product += term;
                }

                const double base = coefficient * product;
                result.imaginary.data()[component] =
                    -(row == column ? base : 0.0) -
                    wavevector(row) * (base * radial_log_derivative * wavevector(column) +
                                       coefficient * derivative_product);
            }
            return result;
        }
    }

    /**
     * @brief Evaluate the smooth long-range derivative at zero displacement.
     * @return Self operator; identically zero for odd total derivative rank.
     */
    [[nodiscard]] self_operator_type self() const noexcept
    {
        auto             result = detail::long_range_derivative_at_origin<operator_rank>(alpha_);
        constexpr double sign   = Convention == MultipoleKernelConvention::raw_derivative
                                      ? 1.0
                                      : (MultipoleOrder % 2 == 0 ? -1.0 : 1.0);
        for (std::size_t component = 0; component < result.size; ++component)
            result.data()[component] *= sign;
        return result;
    }

    /// @brief Self operator is cell-independent at fixed Cartesian sources and alpha.
    [[nodiscard]] self_operator_type self_strain(std::size_t row, std::size_t column) const noexcept
    {
        assert(row < 3 && column < 3);
        return {};
    }

    /**
     * @brief Evaluate the reciprocal zero-mode contribution.
     * @param context Boundary data for a uniform field zero mode.
     * @return Boundary field for a scalar charge or dipole field; zero for
     * higher source ranks and spatial derivatives.
     */
    [[nodiscard]] result_type zero_mode(const zero_mode_context_type& context) const noexcept
    {
        if constexpr (DerivativeOrder == 0 && MultipoleOrder <= 1)
        {
            assert(context.volume > 0.0);
            assert(context.external_permittivity >= 1.0);
            const double prefactor = -4.0 * std::numbers::pi /
                                     ((2.0 * context.external_permittivity + 1.0) * context.volume);

            result_type result;
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                result(axis) = prefactor * context.total_dipole(axis);
            }
            return result;
        }
        else
        {
            static_cast<void>(context);
            return {};
        }
    }

    /**
     * @brief Boundary-field response, including its moment and volume dependence.
     *
     * For charge sources, total_dipole = sum(q_i r_i) deforms with the positions.
     * For dipole sources, total_dipole = sum(mu_i) stays fixed in Cartesian axes.
     * Exterior permittivity stays fixed in both cases. Higher derivatives and
     * higher multipole ranks have identically zero boundary contributions.
     */
    [[nodiscard]] result_type zero_mode_strain(const zero_mode_context_type& context,
                                               std::size_t                   row,
                                               std::size_t                   column) const noexcept
    {
        assert(row < 3 && column < 3);
        result_type result;
        if constexpr (DerivativeOrder == 0 && MultipoleOrder <= 1)
        {
            const auto field = zero_mode(context);
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                // d(1/V)/d epsilon_ab = -delta_ab/V.
                result(axis) = row == column ? -field(axis) : 0.0;
                if constexpr (MultipoleOrder == 0)
                {
                    // dM_c/d epsilon_ab = delta_ca M_b for position-carried charge moments.
                    if (axis == row) result(axis) += field(column);
                }
            }
        }
        return result;
    }

   private:
    double alpha_;
};

static_assert(EwaldKernel<MultipoleKernel<0>>);
static_assert(EwaldKernel<MultipoleKernel<0, 1>>);
static_assert(EwaldKernel<MultipoleKernel<1>>);
static_assert(EwaldKernel<MultipoleKernel<2, 1, MultipoleKernelConvention::raw_derivative>>);

}  // namespace libewald
