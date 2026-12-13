#pragma once

/**
 * @file detail/multipole_helpers.hpp
 * @brief Shared radial preparation and polynomial helpers for multipole kernels.
 *
 * This header contains the representation-independent algebra used by the
 * Cartesian, symmetric, and tesseral kernels. It deliberately does not know
 * about a particular source basis or operator layout. Kernel headers add
 * their own compile-time or runtime component mapping on top.
 */

#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/core/tensor.hpp>
#include <numbers>
#include <type_traits>

namespace libewald::detail
{
/**
 * @brief Derivatives with respect to ``s = r.r`` of ``erfc(alpha*sqrt(s))/sqrt(s)``.
 *
 * @param alpha Positive Gaussian splitting parameter.
 * @param radius_squared Positive squared displacement length.
 * @param maximum_order Highest radial derivative to write, including order zero.
 * @param derivatives Destination with at least ``maximum_order + 1`` entries.
 */
template <std::floating_point Real>
LIBEWALD_HOST_DEVICE void short_range_radial_derivatives_into(Real        alpha,
                                                              Real        radius_squared,
                                                              std::size_t maximum_order,
                                                              Real*       derivatives) noexcept
{
    const Real radius       = std::sqrt(radius_squared);
    const Real scaled       = alpha * radius;
    const Real scaled_sq    = scaled * scaled;
    const Real gaussian     = std::exp(-scaled_sq);
    const Real screened     = std::erfc(scaled);
    Real       gamma_upper  = screened / std::numbers::inv_sqrtpi_v<Real>;
    Real       scaled_power = scaled;
    Real       radius_power = radius;

    derivatives[0] = screened / radius;
    for (std::size_t order = 1; order <= maximum_order; ++order)
    {
        gamma_upper =
            (static_cast<Real>(order) - Real{0.5}) * gamma_upper + scaled_power * gaussian;
        radius_power *= radius_squared;
        const Real sign    = order % 2 == 0 ? Real{1} : -Real{1};
        derivatives[order] = sign * gamma_upper * std::numbers::inv_sqrtpi_v<Real> / radius_power;
        scaled_power *= scaled_sq;
    }
}

/** @brief Static storage wrapper around the runtime-order radial recurrence. */
template <std::size_t MaximumOrder, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE std::array<Real, MaximumOrder + 1>
short_range_radial_derivatives(Real alpha, Real radius_squared) noexcept
{
    std::array<Real, MaximumOrder + 1> derivatives{};
    short_range_radial_derivatives_into(alpha, radius_squared, MaximumOrder, derivatives.data());
    return derivatives;
}

/**
 * @brief Pair-local radial derivatives and coordinate powers.
 *
 * ``radial[n]`` differentiates with respect to ``s = r.r`` and
 * ``powers[axis][n]`` stores the corresponding coordinate power. The layout
 * contains every order from zero through ``MaximumRank`` so several
 * derivative orders can reuse one preparation.
 */
template <std::size_t MaximumRank, std::floating_point Real>
struct ShortRangePreparation
{
    std::array<Real, MaximumRank + 1>                radial;
    std::array<std::array<Real, MaximumRank + 1>, 3> powers;
};

/**
 * @brief Prepare radial derivatives and coordinate powers for one displacement.
 *
 * Kernel signs, source multiplicities, and Stone damping are applied by the
 * operator builder that consumes this preparation.
 */
template <std::size_t MaximumRank, std::floating_point Real>
[[nodiscard]] LIBEWALD_HOST_DEVICE ShortRangePreparation<MaximumRank, Real> prepare_short_range(
    Real alpha, const Tensor<Real, 3>& displacement) noexcept
{
    ShortRangePreparation<MaximumRank, Real> result{};
    Real                                     radius_squared = Real{0};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        radius_squared += displacement(axis) * displacement(axis);
        result.powers[axis][0] = Real{1};
        for (std::size_t power = 1; power <= MaximumRank; ++power)
            result.powers[axis][power] = result.powers[axis][power - 1] * displacement(axis);
    }
    assert(radius_squared > Real{0});
    result.radial = short_range_radial_derivatives<MaximumRank>(alpha, radius_squared);
    return result;
}

/**
 * @brief Chain-rule weight for ``n`` equal-axis derivatives with ``p`` pairs.
 *
 * The grouped coefficient is
 * ``n! * 2^(n-2p) / (p! * (n-2p)!)``. It combines identical
 * Kronecker-delta pairing terms before runtime evaluation.
 */
LIBEWALD_HOST_DEVICE constexpr double radial_polynomial_coefficient(std::size_t n,
                                                                    std::size_t p) noexcept
{
    double value = 1;
    for (std::size_t i = 0; i < 2 * p; ++i) value *= static_cast<double>(n - i);
    for (std::size_t i = 1; i <= p; ++i) value /= static_cast<double>(i);
    for (std::size_t i = 0; i < n - 2 * p; ++i) value *= 2;
    return value;
}

/** @brief One monomial in a prepared radial Cartesian derivative. */
template <class Coefficient = double>
struct ShortRangePolynomialTerm
{
    std::array<std::size_t, 3> powers;
    std::size_t                radial_order;
    Coefficient                coefficient;
};

/**
 * @brief Evaluate one prepared radial polynomial term.
 *
 * ``Preparation`` must provide ``radial`` and ``powers`` arrays, while
 * ``Term`` provides ``powers``, ``radial_order``, and ``coefficient``.
 */
template <class Preparation, class Term>
[[nodiscard]] LIBEWALD_HOST_DEVICE auto evaluate_short_range_polynomial_term(
    const Preparation& prepared, const Term& term) noexcept
{
    using Real = typename std::remove_cvref_t<decltype(prepared.radial)>::value_type;
    return static_cast<Real>(term.coefficient) * prepared.radial[term.radial_order] *
           prepared.powers[0][term.powers[0]] * prepared.powers[1][term.powers[1]] *
           prepared.powers[2][term.powers[2]];
}
}  // namespace libewald::detail
