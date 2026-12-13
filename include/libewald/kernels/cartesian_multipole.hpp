#pragma once

/**
 * @file kernels/cartesian_multipole.hpp
 * @brief Ewald kernels for Cartesian multipoles and their field derivatives.
 */

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor.hpp>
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
 * boundary-dependent linear potential and uniform potential gradient. Higher
 * source ranks and potential derivatives of order two or more use a zero
 * boundary contribution, but retain this context type so one
 * generic kernel can represent all of them.
 */
template <std::floating_point Real = double>
struct MultipoleZeroModeContext
{
    Tensor<Real, 3> total_dipole;      ///< Dipole moment of the source distribution.
    Real            volume = Real{1};  ///< Positive periodic-cell volume.
    Real            external_permittivity =
        std::numeric_limits<Real>::infinity();  ///< Relative exterior permittivity.
};

/** @brief Runtime source sign convention used by a multipole interaction operator. */
enum class MultipoleKernelConvention
{
    physical_potential,  ///< Include the potential source sign (-1)^MultipoleOrder.
    raw_derivative       ///< Represent the unsigned Cartesian derivative tensor.
};

/** @brief Select potential derivatives or electric-field derivatives at runtime. */
enum class MultipoleResultConvention
{
    potential_derivative,  ///< Return the requested derivative of the potential.
    electric_field         ///< Negate potential derivatives; requires derivative order >= 1.
};

/** @brief Runtime conventions shared by all multipole representations.
 * Source signs account for differentiating with respect to the source position.
 * The result convention independently supplies E=-grad(phi). Derivative orders
 * always count potential derivatives, including when electric_field is selected.
 * Derivative kernels and bundles inherit both options without new template types.
 */
struct MultipoleOptions
{
    /// Include the physical source sign, or expect it in the supplied moments.
    MultipoleKernelConvention source_convention = MultipoleKernelConvention::physical_potential;
    /// Return potential derivatives, or negate them to obtain field derivatives.
    MultipoleResultConvention result_convention = MultipoleResultConvention::potential_derivative;
};

namespace detail
{
template <std::floating_point Real, std::size_t... Axes>
auto cartesian_tensor_type(std::index_sequence<Axes...>)
    -> Tensor<Real, (static_cast<void>(Axes), std::size_t{3})...>;

/// @brief Rank-``Rank`` Cartesian tensor with extent three on every axis.
template <std::size_t Rank, std::floating_point Real = double>
using CartesianTensor = decltype(cartesian_tensor_type<Real>(std::make_index_sequence<Rank>{}));

template <std::size_t Rank>
[[nodiscard]] LIBEWALD_HOST_DEVICE constexpr std::array<std::size_t, Rank> cartesian_indices(
    std::size_t linear_index) noexcept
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
template <std::size_t MaximumOrder, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE std::array<Real, MaximumOrder + 1>
short_range_radial_derivatives(Real alpha, Real radius_squared) noexcept
{
    const Real radius       = std::sqrt(radius_squared);
    const Real scaled       = alpha * radius;
    const Real scaled_sq    = scaled * scaled;
    const Real gaussian     = std::exp(-scaled_sq);
    const Real screened     = std::erfc(scaled);
    Real       gamma_upper  = screened / std::numbers::inv_sqrtpi_v<Real>;
    Real       scaled_power = scaled;
    Real       radius_power = radius;

    std::array<Real, MaximumOrder + 1> derivatives{};
    derivatives[0] = screened / radius;
    for (std::size_t order = 1; order <= MaximumOrder; ++order)
    {
        gamma_upper =
            (static_cast<Real>(order) - Real{0.5}) * gamma_upper + scaled_power * gaussian;
        radius_power *= radius_squared;
        const Real sign    = order % 2 == 0 ? Real{1} : -Real{1};
        derivatives[order] = sign * gamma_upper * std::numbers::inv_sqrtpi_v<Real> / radius_power;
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
template <std::size_t Rank, std::floating_point Real, std::size_t First = 0>
[[nodiscard]] LIBEWALD_HOST_DEVICE Real
sum_radial_derivative_pairings(const std::array<std::size_t, Rank>& indices,
                               const Tensor<Real, 3>&               displacement,
                               const std::array<Real, Rank + 1>&    radial_derivatives,
                               std::array<bool, Rank>&              used,
                               std::size_t                          pair_count,
                               Real                                 unpaired_product) noexcept
{
    // Advancing a compile-time index bounds the call graph. CUDA can inline
    // these calls instead of requiring a dynamically sized recursion stack.
    if constexpr (First == Rank)
    {
        const std::size_t radial_order = Rank - pair_count;
        return std::ldexp(radial_derivatives[radial_order], static_cast<int>(radial_order)) *
               unpaired_product;
    }
    else
    {
        if (used[First])
            return sum_radial_derivative_pairings<Rank, Real, First + 1>(
                indices, displacement, radial_derivatives, used, pair_count, unpaired_product);

        used[First] = true;
        // Leave this index unpaired, which contributes the corresponding r_i.
        Real result = sum_radial_derivative_pairings<Rank, Real, First + 1>(
            indices,
            displacement,
            radial_derivatives,
            used,
            pair_count,
            unpaired_product * displacement(indices[First]));
        for (std::size_t second = First + 1; second < Rank; ++second)
        {
            // A pair contributes delta_ij, so it is nonzero only for equal axes.
            if (!used[second] && indices[First] == indices[second])
            {
                used[second] = true;
                result += sum_radial_derivative_pairings<Rank, Real, First + 1>(indices,
                                                                                displacement,
                                                                                radial_derivatives,
                                                                                used,
                                                                                pair_count + 1,
                                                                                unpaired_product);
                used[second] = false;
            }
        }
        used[First] = false;
        return result;
    }
}

template <std::size_t Rank, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE Real
short_range_cartesian_component(const Tensor<Real, 3>&               displacement,
                                const std::array<Real, Rank + 1>&    radial_derivatives,
                                const std::array<std::size_t, Rank>& indices) noexcept
{
    std::array<bool, Rank> used{};
    return sum_radial_derivative_pairings(
        indices, displacement, radial_derivatives, used, 0, Real{1});
}

template <std::size_t Rank, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE Real
short_range_cartesian_component(Real                                 alpha,
                                const Tensor<Real, 3>&               displacement,
                                const std::array<std::size_t, Rank>& indices) noexcept
{
    Real radius_squared = Real{0};
    for (std::size_t axis = 0; axis < 3; ++axis)
        radius_squared += displacement(axis) * displacement(axis);
    assert(radius_squared > Real{0});

    return short_range_cartesian_component<Rank>(
        displacement, short_range_radial_derivatives<Rank>(alpha, radius_squared), indices);
}

template <std::size_t Rank, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE CartesianTensor<Rank, Real> short_range_cartesian_derivative(
    Real alpha, const Tensor<Real, 3>& displacement, Real scale = Real{1}) noexcept
{
    CartesianTensor<Rank, Real> result;
    Real                        radius_squared = Real{0};
    for (std::size_t axis = 0; axis < 3; ++axis)
        radius_squared += displacement(axis) * displacement(axis);
    assert(radius_squared > Real{0});
    const auto radial_derivatives = short_range_radial_derivatives<Rank>(alpha, radius_squared);
    for (std::size_t component = 0; component < result.size; ++component)
        result.data()[component] =
            scale * short_range_cartesian_component<Rank>(
                        displacement, radial_derivatives, cartesian_indices<Rank>(component));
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
template <std::size_t Rank, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE Real count_complete_delta_pairings(
    const std::array<std::size_t, Rank>& indices, std::array<bool, Rank>& used) noexcept
{
    // A nonzero Kronecker pair joins equal axes. For n occurrences of one
    // axis there are (n-1)!! perfect pairings if n is even, and none otherwise.
    // Axis groups are independent, so their counts multiply. This avoids
    // recursive device calls (and their potentially overflowing CUDA stack).
    std::array<std::size_t, 3> counts{};
    for (std::size_t i = 0; i < Rank; ++i)
        if (!used[i]) ++counts[indices[i]];
    Real result = Real{1};
    for (const auto count : counts)
    {
        if (count % 2 != 0) return Real{0};
        for (std::size_t n = 1; n < count; n += 2) result *= static_cast<Real>(n);
    }
    return result;
}

template <std::size_t Rank, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE CartesianTensor<Rank, Real> long_range_derivative_at_origin(
    Real alpha, Real scale = Real{1}) noexcept
{
    CartesianTensor<Rank, Real> result;
    if constexpr (Rank % 2 != 0)
    {
        return result;
    }

    constexpr std::size_t pair_count  = Rank / 2;
    Real                  alpha_power = Real{1};
    for (std::size_t power = 0; power < Rank + 1; ++power)
    {
        alpha_power *= alpha;
    }
    const Real sign        = pair_count % 2 == 0 ? Real{1} : -Real{1};
    const Real coefficient = scale * sign * std::ldexp(Real{2}, static_cast<int>(pair_count)) *
                             alpha_power * std::numbers::inv_sqrtpi_v<Real> /
                             static_cast<Real>(Rank + 1);

    for (std::size_t component = 0; component < result.size; ++component)
    {
        const auto             indices = cartesian_indices<Rank>(component);
        std::array<bool, Rank> used{};
        result.data()[component] =
            coefficient * count_complete_delta_pairings<Rank, Real>(indices, used);
    }
    return result;
}

template <std::size_t Rank, std::floating_point Real>
LIBEWALD_HOST_DEVICE void fill_reciprocal_derivative(CartesianTensor<Rank, Real>& result,
                                                     const Tensor<Real, 3>&       wavevector,
                                                     Real prefactor) noexcept
{
    for (std::size_t component = 0; component < result.size; ++component)
    {
        const auto indices = cartesian_indices<Rank>(component);
        Real       value   = prefactor;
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
 * @tparam Real Floating-point scalar used for coordinates, sources, and results.
 * @tparam MultipoleOrder Rank of each source multipole.
 * @tparam DerivativeOrder Number of spatial derivatives applied to the potential.
 *
 * By default the order-zero result is the scalar potential. Order D returns its D-th
 * Cartesian derivative; in particular, the electric field is minus the
 * order-one result. With source rank L the unsplit interaction is
 *
 * @f[
 *   K_{a_1\ldots a_D,b_1\ldots b_L}(\mathbf r)
 *   = C_L\partial_{a_1}\cdots\partial_{a_D}
 *     \partial_{b_1}\cdots\partial_{b_L}\frac{1}{r},
 * @f]
 *
 * where C_L = (-1)^L for the physical_potential source convention and C_L = 1
 * for raw_derivative. The runtime electric_field result convention negates this
 * operator and requires D >= 1, returning E at D=1 and grad(E) at D=2.
 * Empty index lists mean no differentiation. Leading axes belong to the
 * result; trailing axes contract with the supplied source moment. Moment
 * normalization factors, such as factorials, belong in the supplied moments.
 * Rank-zero sources are charges and rank-one sources are Cartesian dipoles.
 * All non-scalar source and result axes have compile-time extent three.
 *
 * Odd total derivative ranks have purely imaginary reciprocal operators. They
 * use ``SplitComplexOperator`` while even ranks retain the cheaper real-tensor
 * representation.
 */
template <std::size_t         MultipoleOrder,
          std::size_t         DerivativeOrder = 0,
          std::floating_point Real            = double>
class CartesianMultipoleKernel
{
    static constexpr std::size_t operator_rank = MultipoleOrder + DerivativeOrder;
    using operator_tensor_type                 = detail::CartesianTensor<operator_rank, Real>;

   public:
    /// Rank of each source multipole.
    static constexpr std::size_t multipole_order = MultipoleOrder;
    /// Number of spatial derivatives of the potential.
    static constexpr std::size_t derivative_order = DerivativeOrder;
    /** @brief Precision used throughout the kernel. */
    using scalar_type = Real;

    /** @brief Three-dimensional displacement or reciprocal vector. */
    using coordinate_type = Tensor<Real, 3>;
    /// Cartesian point multipole source.
    using source_type = detail::CartesianTensor<MultipoleOrder, Real>;
    /// Potential derivative tensor with rank ``DerivativeOrder``.
    using result_type = detail::CartesianTensor<DerivativeOrder, Real>;
    /// Short-range operator with source and result axes.
    using real_space_operator_type = operator_tensor_type;
    /// Real operator for even rank; split-complex operator for odd rank.
    using reciprocal_space_operator_type =
        std::conditional_t<operator_rank % 2 == 0,
                           operator_tensor_type,
                           SplitComplexOperator<operator_tensor_type, false, true>>;
    /// Smooth long-range derivative at zero displacement.
    using self_operator_type = operator_tensor_type;
    /// Boundary data for the uniform field zero mode.
    using zero_mode_context_type = MultipoleZeroModeContext<Real>;

    /**
     * @brief Kernel type for an additional spatial derivative order.
     *
     * The derivative axes are appended to ``result_type``.  This alias is
     * consumed by ``SpatialDerivativeBundle`` to evaluate several spatial
     * derivatives from one reciprocal-space transform.
     */
    template <std::size_t AdditionalOrder>
    using spatial_derivative_kernel =
        CartesianMultipoleKernel<MultipoleOrder, DerivativeOrder + AdditionalOrder, Real>;

    /**
     * @brief Construct a Cartesian multipole kernel.
     * @param alpha Positive Gaussian splitting parameter in inverse-length units.
     * @param options Runtime source and result signs, inherited by derivatives.
     * @pre electric_field results require DerivativeOrder >= 1.
     * The prefactor is resolved once here and included in operator construction;
     * no separate pass over particle results is required.
     */
    LIBEWALD_HOST_DEVICE explicit CartesianMultipoleKernel(Real             alpha,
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
        assert(alpha > Real{0});
    }

    /** @brief Construct the kernel used for an additional spatial derivative. */
    template <std::size_t AdditionalOrder>
    [[nodiscard]] LIBEWALD_HOST_DEVICE spatial_derivative_kernel<AdditionalOrder>
                                       spatial_derivative() const noexcept
    {
        return spatial_derivative_kernel<AdditionalOrder>(alpha_, options_);
    }

    /// @brief Return the Gaussian splitting parameter.
    [[nodiscard]] Real alpha() const noexcept { return alpha_; }

    /// Runtime conventions inherited by every additional derivative.
    [[nodiscard]] LIBEWALD_HOST_DEVICE MultipoleOptions options() const noexcept
    {
        return options_;
    }

    /**
     * @brief Evaluate the requested derivative of ``erfc(alpha*r) / r``.
     * @param displacement Nonzero real-space displacement vector.
     * @param output Destination for rank-``MultipoleOrder + DerivativeOrder`` short-range operator.
     */
    LIBEWALD_HOST_DEVICE void real_space(
        const coordinate_type&                                      displacement,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(
            output,
            detail::short_range_cartesian_derivative<operator_rank>(
                alpha_, displacement, prefactor_));
    }

    /**
     * @brief Short-range field operator derivative under r' = (I + epsilon) r.
     *
     * The additional Cartesian derivative is contracted with r_column.
     * Source components and alpha stay fixed; no energy contraction is involved.
     */
    LIBEWALD_HOST_DEVICE void real_space_strain(
        const coordinate_type&                                      displacement,
        std::size_t                                                 row,
        std::size_t                                                 column,
        libewald::detail::kernel_output_t<real_space_operator_type> output) const noexcept
    {
        assert(row < 3 && column < 3);
        const auto gradient =
            detail::short_range_cartesian_derivative<operator_rank + 1>(alpha_, displacement);
        const Real               sign = prefactor_;
        real_space_operator_type result;
        for (std::size_t component = 0; component < result.size; ++component)
            result.data()[component] =
                sign * gradient.data()[component * 3 + row] * displacement(column);
        libewald::detail::write_kernel_output(output, result);
    }

    /**
     * @brief Evaluate the Fourier-transformed long-range derivative operator.
     * @param wavevector Nonzero reciprocal-space vector.
     * @param output Destination for real or split-complex reciprocal operator without the volume
     * factor.
     */
    LIBEWALD_HOST_DEVICE void reciprocal_space(
        const coordinate_type&                                            wavevector,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        Real wavevector_squared = Real{0};
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            wavevector_squared += wavevector(axis) * wavevector(axis);
        }
        assert(wavevector_squared > Real{0});

        const Real magnitude        = Real{4} * std::numbers::pi_v<Real> *
                                      std::exp(-wavevector_squared / (Real{4} * alpha_ * alpha_)) /
                                      wavevector_squared;
        constexpr std::size_t phase = operator_rank % 4;
        const Real            source_sign = prefactor_;
        if constexpr (operator_rank % 2 == 0)
        {
            reciprocal_space_operator_type result;
            constexpr Real                 derivative_sign = phase == 0 ? Real{1} : -Real{1};
            detail::fill_reciprocal_derivative<operator_rank>(
                result, wavevector, source_sign * derivative_sign * magnitude);
            libewald::detail::write_kernel_output(output, result);
            return;
        }
        else
        {
            reciprocal_space_operator_type result;
            constexpr Real                 derivative_sign = phase == 1 ? Real{1} : -Real{1};
            detail::fill_reciprocal_derivative<operator_rank>(
                result.imaginary, wavevector, source_sign * derivative_sign * magnitude);
            libewald::detail::write_kernel_output(output, result);
            return;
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
     * @param output Writable reciprocal operator with the kernel's Cartesian shape.
     */
    LIBEWALD_HOST_DEVICE void reciprocal_space_strain(
        const coordinate_type&                                            wavevector,
        std::size_t                                                       row,
        std::size_t                                                       column,
        libewald::detail::kernel_output_t<reciprocal_space_operator_type> output) const noexcept
    {
        assert(row < 3);
        assert(column < 3);
        Real wavevector_squared = Real{0};
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            wavevector_squared += wavevector(axis) * wavevector(axis);
        }
        assert(wavevector_squared > Real{0});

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
            reciprocal_space_operator_type result;
            for (std::size_t component = 0; component < result.size; ++component)
            {
                const auto indices = detail::cartesian_indices<operator_rank>(component);
                Real       product = Real{1};
                for (const std::size_t axis : indices)
                {
                    product *= wavevector(axis);
                }

                Real derivative_product = Real{0};
                for (std::size_t differentiated = 0; differentiated < operator_rank;
                     ++differentiated)
                {
                    if (indices[differentiated] != column)
                    {
                        continue;
                    }
                    Real term = Real{1};
                    for (std::size_t factor = 0; factor < operator_rank; ++factor)
                    {
                        if (factor != differentiated)
                        {
                            term *= wavevector(indices[factor]);
                        }
                    }
                    derivative_product += term;
                }

                const Real base = coefficient * product;
                result.data()[component] =
                    -(row == column ? base : Real{0}) -
                    wavevector(row) * (base * radial_log_derivative * wavevector(column) +
                                       coefficient * derivative_product);
            }
            libewald::detail::write_kernel_output(output, result);
            return;
        }
        else
        {
            reciprocal_space_operator_type result;
            for (std::size_t component = 0; component < result.imaginary.size; ++component)
            {
                const auto indices = detail::cartesian_indices<operator_rank>(component);
                Real       product = Real{1};
                for (const std::size_t axis : indices)
                {
                    product *= wavevector(axis);
                }

                Real derivative_product = Real{0};
                for (std::size_t differentiated = 0; differentiated < operator_rank;
                     ++differentiated)
                {
                    if (indices[differentiated] != column)
                    {
                        continue;
                    }
                    Real term = Real{1};
                    for (std::size_t factor = 0; factor < operator_rank; ++factor)
                    {
                        if (factor != differentiated)
                        {
                            term *= wavevector(indices[factor]);
                        }
                    }
                    derivative_product += term;
                }

                const Real base = coefficient * product;
                result.imaginary.data()[component] =
                    -(row == column ? base : Real{0}) -
                    wavevector(row) * (base * radial_log_derivative * wavevector(column) +
                                       coefficient * derivative_product);
            }
            libewald::detail::write_kernel_output(output, result);
            return;
        }
    }

    /**
     * @brief Evaluate the smooth long-range derivative at zero displacement.
     * @param output Destination for self operator; identically zero for odd total derivative rank.
     */
    LIBEWALD_HOST_DEVICE void self(
        libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        libewald::detail::write_kernel_output(
            output, detail::long_range_derivative_at_origin<operator_rank>(alpha_, prefactor_));
    }

    /// @brief Self operator is cell-independent at fixed Cartesian sources and alpha.
    LIBEWALD_HOST_DEVICE void self_strain(
        std::size_t                                           row,
        std::size_t                                           column,
        libewald::detail::kernel_output_t<self_operator_type> output) const noexcept
    {
        assert(row < 3 && column < 3);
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

   private:
    Real             alpha_;
    MultipoleOptions options_;
    Real             prefactor_;
};

static_assert(EwaldKernel<CartesianMultipoleKernel<0>>);
static_assert(EwaldKernel<CartesianMultipoleKernel<0, 1>>);
static_assert(EwaldKernel<CartesianMultipoleKernel<1>>);
static_assert(EwaldKernel<CartesianMultipoleKernel<2, 1>>);

}  // namespace libewald
