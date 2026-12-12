#pragma once

/**
 * @file kernels/multipole_conversion.hpp
 * @brief Conversions between Cartesian, packed-symmetric, and tesseral moments.
 *
 * The packed-symmetric representation stores one value for each unordered
 * Cartesian index tuple.  The tesseral representation used here is the real,
 * orthonormal solid-harmonic basis for every compile-time rank.  Both
 * conversions are device-callable so kernels can perform them inside their
 * contraction operation without temporary host-side expansion.
 */

#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/core/symmetric_cartesian.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <limits>
#include <type_traits>
#include <utility>

namespace libewald::multipole
{
namespace detail
{
/// @brief Compile-time binomial coefficient for small tensor dimensions.
LIBEWALD_HOST_DEVICE constexpr std::size_t binomial(std::size_t n, std::size_t k) noexcept
{
    if (k > n) return 0;
    if (k > n - k) k = n - k;
    std::size_t result = 1;
    for (std::size_t i = 1; i <= k; ++i)
    {
        result = result * (n - k + i) / i;
    }
    return result;
}

/// @brief Number of unordered triples of Cartesian indices with repetition.
template <std::size_t Rank>
inline constexpr std::size_t symmetric_component_count =
    SymmetricCartesianLayout<Rank>::component_count;

template <std::size_t Rank, class Real>
struct symmetric_source
{
    using type = Tensor<Real, symmetric_component_count<Rank>>;
};

template <class Real>
struct symmetric_source<0, Real>
{
    using type = Tensor<Real>;
};

template <std::size_t Rank, class Real>
struct tesseral_source
{
    using type = Tensor<Real, 2 * Rank + 1>;
};

template <class Real>
struct tesseral_source<0, Real>
{
    using type = Tensor<Real>;
};

template <std::size_t FieldRank, std::size_t SourceRank, class Real>
struct packed_operator_type
{
    using type =
        Tensor<Real, symmetric_component_count<FieldRank>, symmetric_component_count<SourceRank>>;
};

template <std::size_t FieldRank, class Real>
struct packed_operator_type<FieldRank, 0, Real>
{
    using type = Tensor<Real, symmetric_component_count<FieldRank>>;
};

template <std::size_t FieldRank, std::size_t SourceRank, class Real>
struct tesseral_operator_type
{
    using type = Tensor<Real, symmetric_component_count<FieldRank>, 2 * SourceRank + 1>;
};

template <std::size_t FieldRank, class Real>
struct tesseral_operator_type<FieldRank, 0, Real>
{
    using type = Tensor<Real, symmetric_component_count<FieldRank>>;
};

LIBEWALD_HOST_DEVICE constexpr std::size_t combinations_from(std::size_t remaining,
                                                             std::size_t minimum) noexcept
{
    // Number of nondecreasing sequences of length `remaining` whose values
    // are selected from [minimum, 2]. This is evaluated in device code without
    // allocating a temporary list.
    return binomial(remaining + 2 - minimum, 2 - minimum);
}

template <std::size_t Rank>
LIBEWALD_HOST_DEVICE constexpr std::size_t symmetric_index(std::size_t linear) noexcept
{
    if constexpr (Rank == 0)
    {
        (void)linear;
        return 0;
    }
    else
    {
        auto indices = libewald::detail::cartesian_indices<Rank>(linear);
        // Sort the small index tuple without std::sort so the conversion is
        // available in CUDA device code as well.
        for (std::size_t i = 1; i < Rank; ++i)
        {
            const std::size_t value = indices[i];
            std::size_t       j     = i;
            while (j > 0 && indices[j - 1] > value)
            {
                indices[j] = indices[j - 1];
                --j;
            }
            indices[j] = value;
        }

        std::size_t result  = 0;
        std::size_t minimum = 0;
        for (std::size_t position = 0; position < Rank; ++position)
        {
            for (std::size_t candidate = minimum; candidate < indices[position]; ++candidate)
            {
                result += combinations_from(Rank - position - 1, candidate);
            }
            minimum = indices[position];
        }
        return result;
    }
}

/// @brief Operator with one packed symmetric field axis and one packed symmetric source axis.
template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real = double>
using PackedSymmetricOperator = typename packed_operator_type<FieldRank, SourceRank, Real>::type;

/// @brief Operator with one packed symmetric field axis and one real tesseral source axis.
template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real = double>
using TesseralOperator = typename tesseral_operator_type<FieldRank, SourceRank, Real>::type;

template <std::size_t Rank>
LIBEWALD_HOST_DEVICE constexpr auto canonical_symmetric_indices(std::size_t packed)
    -> std::array<std::size_t, Rank>
{
    if constexpr (Rank == 0)
    {
        (void)packed;
        return {};
    }
    else
    {
        std::array<std::size_t, Rank> result{};
        std::size_t                   minimum = 0;
        for (std::size_t position = 0; position < Rank; ++position)
        {
            const std::size_t remaining = Rank - position - 1;
            for (std::size_t candidate = minimum; candidate < 3; ++candidate)
            {
                const std::size_t block = combinations_from(remaining, candidate);
                if (packed < block)
                {
                    result[position] = candidate;
                    minimum          = candidate;
                    break;
                }
                packed -= block;
            }
        }
        return result;
    }
}

/// @brief Cartesian offset of the canonical representative of a packed component.
template <std::size_t Rank>
LIBEWALD_HOST_DEVICE constexpr std::size_t canonical_cartesian_offset(std::size_t packed) noexcept
{
    std::size_t result = 0;
    for (auto axis : canonical_symmetric_indices<Rank>(packed)) result = 3 * result + axis;
    return result;
}

template <std::size_t Rank>
LIBEWALD_HOST_DEVICE constexpr std::size_t symmetric_multiplicity(std::size_t packed) noexcept
{
    const auto                 indices = canonical_symmetric_indices<Rank>(packed);
    std::array<std::size_t, 3> counts{};
    for (const auto axis : indices) ++counts[axis];
    std::size_t result = 1;
    for (std::size_t i = 2; i <= Rank; ++i) result *= i;
    for (const auto count : counts)
        for (std::size_t i = 2; i <= count; ++i) result /= i;
    return result;
}

// The exponent range bounds the number of halving steps needed by Newton's
// method with the initial estimate below, including subnormal values. Ordinary
// inputs converge much earlier, so this is a safety bound rather than the
// expected iteration count.
inline constexpr unsigned constexpr_sqrt_max_iterations =
    static_cast<unsigned>(std::numeric_limits<double>::max_exponent);

LIBEWALD_HOST_DEVICE constexpr double constexpr_sqrt(double value) noexcept
{
    if (!(value >= 0.0)) return std::numeric_limits<double>::quiet_NaN();
    if (value == 0.0) return 0.0;
    if (value == std::numeric_limits<double>::infinity()) return value;
    double estimate = value > 1.0 ? value : 1.0;
    for (unsigned iteration = 0; iteration != constexpr_sqrt_max_iterations; ++iteration)
    {
        const double next = 0.5 * (estimate + value / estimate);
        if (next == estimate) return next;
        estimate = next;
    }
    return estimate;
}

LIBEWALD_HOST_DEVICE constexpr double factorial(std::size_t n) noexcept
{
    double result = 1.0;
    for (std::size_t i = 2; i <= n; ++i) result *= static_cast<double>(i);
    return result;
}

LIBEWALD_HOST_DEVICE constexpr double multinomial(std::size_t total,
                                                  std::size_t first,
                                                  std::size_t second,
                                                  std::size_t third) noexcept
{
    return factorial(total) / (factorial(first) * factorial(second) * factorial(third));
}

/** @brief Unnormalized real solid-harmonic tensor component. */
template <std::size_t Rank>
LIBEWALD_HOST_DEVICE constexpr double raw_tesseral_component(
    const std::array<std::size_t, Rank>& indices, std::size_t basis) noexcept
{
    std::array<std::size_t, 3> counts{};
    for (const auto axis : indices) ++counts[axis];
    const std::size_t m       = basis == 0 ? 0 : (basis + 1) / 2;
    const bool        sine    = basis != 0 && basis % 2 == 0;
    const std::size_t z_power = Rank - m;
    double            value   = 0.0;

    for (std::size_t k = 0; k <= z_power / 2; ++k)
    {
        const std::size_t remaining = Rank - 2 * k - m;
        double            two_power = 1.0;
        for (std::size_t power = 0; power != Rank; ++power) two_power *= 2.0;
        const double legendre =
            (k % 2 == 0 ? 1.0 : -1.0) * factorial(2 * Rank - 2 * k) /
            (two_power * factorial(k) * factorial(Rank - k) * factorial(remaining));
        for (std::size_t y_power = 0; y_power <= m; ++y_power)
        {
            const std::size_t x_power   = m - y_power;
            const double      xy        = factorial(m) / (factorial(x_power) * factorial(y_power));
            const int         phase     = static_cast<int>(y_power % 4);
            const bool        imaginary = y_power % 2 != 0;
            if (imaginary != sine) continue;
            const double angular_sign = phase < 2 ? 1.0 : -1.0;
            for (std::size_t px = 0; px <= k; ++px)
                for (std::size_t py = 0; py <= k - px; ++py)
                {
                    const std::size_t pz = k - px - py;
                    if (x_power + 2 * px != counts[0] || y_power + 2 * py != counts[1] ||
                        z_power - 2 * k + 2 * pz != counts[2])
                        continue;
                    value += legendre * xy * angular_sign * multinomial(k, px, py, pz);
                }
        }
    }
    return value / multinomial(Rank, counts[0], counts[1], counts[2]);
}

template <std::size_t Rank>
LIBEWALD_HOST_DEVICE constexpr double tesseral_norm_squared(std::size_t basis) noexcept
{
    const std::size_t m                = basis == 0 ? 0 : (basis + 1) / 2;
    double            central_binomial = factorial(2 * Rank);
    if constexpr (Rank > 0)
        for (std::size_t i = 0; i < Rank; ++i)
            central_binomial /= static_cast<double>(2 * (i + 1) * (i + 1));
    const double associated_factor = factorial(Rank + m) / factorial(Rank - m);
    return central_binomial * associated_factor * (m == 0 ? 1.0 : 0.5);
}

/// @brief Coefficient of a tesseral source component in one canonical Cartesian component.
template <std::size_t Rank, std::floating_point Real>
LIBEWALD_HOST_DEVICE constexpr Real tesseral_basis_coefficient(
    const std::array<std::size_t, Rank>& indices, std::size_t basis)
{
    return static_cast<Real>(raw_tesseral_component<Rank>(indices, basis) /
                             constexpr_sqrt(tesseral_norm_squared<Rank>(basis)));
}

/**
 * @brief Compile-time coefficients for the packed-to-tesseral transformation.
 *
 * Operator construction runs once per displacement or reciprocal mode. Keeping
 * these coefficients in a static table removes factorial and normalization work
 * from those hot paths while preserving the same device-callable representation.
 */
template <std::size_t Rank, std::floating_point Real>
LIBEWALD_HOST_DEVICE constexpr auto tesseral_basis_coefficients() noexcept
    -> std::array<Real, symmetric_component_count<Rank>*(Rank == 0 ? 1 : 2 * Rank + 1)>
{
    constexpr std::size_t basis_count = Rank == 0 ? 1 : 2 * Rank + 1;
    std::array<Real, symmetric_component_count<Rank> * basis_count> result{};
    for (std::size_t component = 0; component < symmetric_component_count<Rank>; ++component)
    {
        const auto indices = canonical_symmetric_indices<Rank>(component);
        for (std::size_t basis = 0; basis < basis_count; ++basis)
            result[component * basis_count + basis] =
                tesseral_basis_coefficient<Rank, Real>(indices, basis);
    }
    return result;
}

/** @brief Pair-dependent radial derivatives and Cartesian powers shared by tensor orders. */
template <std::size_t MaximumRank, class Real>
struct ShortRangePreparation
{
    std::array<Real, MaximumRank + 1>                radial;
    std::array<std::array<Real, MaximumRank + 1>, 3> powers;
};

template <std::size_t MaximumRank, class Real>
LIBEWALD_HOST_DEVICE auto prepare_short_range(Real alpha, const Tensor<Real, 3>& r) noexcept
{
    ShortRangePreparation<MaximumRank, Real> result;
    Real                                     radius_squared = 0;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        radius_squared += r(axis) * r(axis);
        result.powers[axis][0] = Real{1};
        for (std::size_t n = 1; n <= MaximumRank; ++n)
            result.powers[axis][n] = result.powers[axis][n - 1] * r(axis);
    }
    assert(radius_squared > Real{0});
    result.radial =
        libewald::detail::short_range_radial_derivatives<MaximumRank>(alpha, radius_squared);
    return result;
}

/// @brief One grouped term of a Cartesian derivative of f(x*x + y*y + z*z).
struct RadialPolynomialTerm
{
    std::size_t x, y, z, radial_order;
    double      coefficient;
};

// For n derivatives along one axis and p equal-axis pairs, the coefficient
// is n! * 2^(n-2p) / (p! * (n-2p)!). It groups all identical pairing terms;
// no pair enumeration, delta tests, or ldexp calls remain in the pair loop.
LIBEWALD_HOST_DEVICE constexpr double radial_polynomial_coefficient(std::size_t n,
                                                                    std::size_t p) noexcept
{
    double value = 1;
    for (std::size_t i = 0; i < 2 * p; ++i) value *= static_cast<double>(n - i);
    for (std::size_t i = 1; i <= p; ++i) value /= static_cast<double>(i);
    for (std::size_t i = 0; i < n - 2 * p; ++i) value *= 2;
    return value;
}

template <std::size_t Rank, std::size_t Component>
LIBEWALD_HOST_DEVICE constexpr auto radial_polynomial_terms() noexcept
{
    constexpr auto counts = []
    {
        std::array<std::size_t, 3> result{};
        for (auto axis : canonical_symmetric_indices<Rank>(Component)) ++result[axis];
        return result;
    }();
    std::array<RadialPolynomialTerm,
               (counts[0] / 2 + 1) * (counts[1] / 2 + 1) * (counts[2] / 2 + 1)>
                terms{};
    std::size_t index = 0;
    for (std::size_t x = 0; x <= counts[0] / 2; ++x)
        for (std::size_t y = 0; y <= counts[1] / 2; ++y)
            for (std::size_t z = 0; z <= counts[2] / 2; ++z)
                terms[index++] = {counts[0] - 2 * x,
                                  counts[1] - 2 * y,
                                  counts[2] - 2 * z,
                                  Rank - x - y - z,
                                  radial_polynomial_coefficient(counts[0], x) *
                                      radial_polynomial_coefficient(counts[1], y) *
                                      radial_polynomial_coefficient(counts[2], z)};
    return terms;
}

template <std::size_t Rank, std::size_t Component, std::size_t MaximumRank, class Real>
LIBEWALD_HOST_DEVICE Real
evaluate_radial_polynomial(const ShortRangePreparation<MaximumRank, Real>& prepared) noexcept
{
    static_assert(Rank <= MaximumRank);
    // Function-local constexpr arrays are also accessible in CUDA device code.
    constexpr auto terms = radial_polynomial_terms<Rank, Component>();
    Real           value = 0;
    for (const auto& term : terms)
        value += static_cast<Real>(term.coefficient) * prepared.radial[term.radial_order] *
                 prepared.powers[0][term.x] * prepared.powers[1][term.y] *
                 prepared.powers[2][term.z];
    return value;
}

template <std::size_t Rank, std::size_t MaximumRank, class Real, std::size_t... Component>
LIBEWALD_HOST_DEVICE auto unique_short_range_derivatives(
    const ShortRangePreparation<MaximumRank, Real>& prepared,
    std::index_sequence<Component...>) noexcept
{
    return std::array<Real, symmetric_component_count<Rank>>{
        evaluate_radial_polynomial<Rank, Component>(prepared)...};
}

/// @brief Map each field/source slot to its unique combined Cartesian derivative.
template <std::size_t FieldRank, std::size_t SourceRank>
LIBEWALD_HOST_DEVICE constexpr auto packed_derivative_indices() noexcept
{
    std::array<std::size_t,
               symmetric_component_count<FieldRank> * symmetric_component_count<SourceRank>>
        indices{};
    for (std::size_t field = 0; field < symmetric_component_count<FieldRank>; ++field)
        for (std::size_t source = 0; source < symmetric_component_count<SourceRank>; ++source)
        {
            std::array<std::size_t, 3> counts{};
            for (auto axis : canonical_symmetric_indices<FieldRank>(field)) ++counts[axis];
            for (auto axis : canonical_symmetric_indices<SourceRank>(source)) ++counts[axis];
            indices[field * symmetric_component_count<SourceRank> + source] =
                SymmetricCartesianLayout<FieldRank + SourceRank>::component_for(
                    counts[0], counts[1], counts[2]);
        }
    return indices;
}

template <std::size_t SourceRank, class Real>
LIBEWALD_HOST_DEVICE constexpr auto packed_source_multiplicities() noexcept
{
    std::array<Real, symmetric_component_count<SourceRank>> values{};
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<Real>(symmetric_multiplicity<SourceRank>(i));
    return values;
}

/**
 * @brief Build a packed real-space operator without materializing Cartesian sources.
 *
 * Each packed source component requests only its canonical Cartesian derivative
 * and receives the corresponding permutation multiplicity. The full Cartesian
 * source tensor and ``CartesianMultipoleKernel`` are never constructed.
 */
template <std::size_t         FieldRank,
          std::size_t         SourceRank,
          std::size_t         MaximumRank,
          std::floating_point Real>
LIBEWALD_HOST_DEVICE auto packed_short_range_operator(
    const ShortRangePreparation<MaximumRank, Real>& prepared, Real sign)
    -> PackedSymmetricOperator<FieldRank, SourceRank, Real>
{
    constexpr auto indices        = packed_derivative_indices<FieldRank, SourceRank>();
    constexpr auto multiplicities = packed_source_multiplicities<SourceRank, Real>();
    const auto     derivatives    = unique_short_range_derivatives<FieldRank + SourceRank>(
        prepared, std::make_index_sequence<symmetric_component_count<FieldRank + SourceRank>>{});
    PackedSymmetricOperator<FieldRank, SourceRank, Real> result;
    for (std::size_t i = 0; i < result.size; ++i)
        result.data()[i] = sign * multiplicities[i % symmetric_component_count<SourceRank>] *
                           derivatives[indices[i]];
    return result;
}

template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real>
LIBEWALD_HOST_DEVICE auto packed_short_range_operator(Real                   alpha,
                                                      const Tensor<Real, 3>& displacement,
                                                      Real                   sign)
    -> PackedSymmetricOperator<FieldRank, SourceRank, Real>
{
    return packed_short_range_operator<FieldRank, SourceRank>(
        prepare_short_range<FieldRank + SourceRank>(alpha, displacement), sign);
}

template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real>
LIBEWALD_HOST_DEVICE auto packed_reciprocal_operator(const Tensor<Real, 3>& wavevector,
                                                     Real                   prefactor)
    -> PackedSymmetricOperator<FieldRank, SourceRank, Real>
{
    using Result = PackedSymmetricOperator<FieldRank, SourceRank, Real>;
    Result result{};
    for (std::size_t output = 0; output < symmetric_component_count<FieldRank>; ++output)
    {
        const auto output_indices = canonical_symmetric_indices<FieldRank>(output);
        for (std::size_t packed = 0; packed < symmetric_component_count<SourceRank>; ++packed)
        {
            const auto source_indices = canonical_symmetric_indices<SourceRank>(packed);
            Real       value          = prefactor;
            for (const auto axis : output_indices) value *= wavevector(axis);
            for (const auto axis : source_indices) value *= wavevector(axis);
            result.data()[output * symmetric_component_count<SourceRank> + packed] =
                value * static_cast<Real>(symmetric_multiplicity<SourceRank>(packed));
        }
    }
    return result;
}

template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real>
LIBEWALD_HOST_DEVICE auto packed_reciprocal_strain_operator(const Tensor<Real, 3>& wavevector,
                                                            std::size_t            row,
                                                            std::size_t            column,
                                                            Real                   coefficient,
                                                            Real radial_log_derivative)
    -> PackedSymmetricOperator<FieldRank, SourceRank, Real>
{
    using Result = PackedSymmetricOperator<FieldRank, SourceRank, Real>;
    Result result{};
    for (std::size_t output = 0; output < symmetric_component_count<FieldRank>; ++output)
    {
        const auto output_indices = canonical_symmetric_indices<FieldRank>(output);
        for (std::size_t packed = 0; packed < symmetric_component_count<SourceRank>; ++packed)
        {
            const auto source_indices = canonical_symmetric_indices<SourceRank>(packed);
            Real       product        = coefficient;
            for (const auto axis : output_indices)
            {
                product *= wavevector(axis);
            }
            for (const auto axis : source_indices)
            {
                product *= wavevector(axis);
            }
            const Real multiplicity = static_cast<Real>(symmetric_multiplicity<SourceRank>(packed));
            product *= multiplicity;

            Real derivative_product = Real{0};
            for (std::size_t factor = 0; factor < FieldRank + SourceRank; ++factor)
            {
                std::size_t axis = 0;
                if (factor < FieldRank)
                    axis = output_indices[factor];
                else
                    axis = source_indices[factor - FieldRank];
                if (axis != column) continue;

                Real term = coefficient * multiplicity;
                for (std::size_t other = 0; other < FieldRank + SourceRank; ++other)
                {
                    if (other == factor) continue;
                    const std::size_t other_axis = other < FieldRank
                                                       ? output_indices[other]
                                                       : source_indices[other - FieldRank];
                    term *= wavevector(other_axis);
                }
                derivative_product += term;
            }
            result.data()[output * symmetric_component_count<SourceRank> + packed] =
                -(row == column ? product : Real{0}) -
                wavevector(row) *
                    (product * radial_log_derivative * wavevector(column) + derivative_product);
        }
    }
    return result;
}

template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real>
LIBEWALD_HOST_DEVICE auto packed_self_operator(Real alpha, Real sign)
    -> PackedSymmetricOperator<FieldRank, SourceRank, Real>
{
    using Result = PackedSymmetricOperator<FieldRank, SourceRank, Real>;
    Result                result{};
    constexpr std::size_t total_rank = FieldRank + SourceRank;
    if constexpr (total_rank % 2 == 0)
    {
        constexpr std::size_t pair_count  = total_rank / 2;
        Real                  alpha_power = Real{1};
        for (std::size_t power = 0; power < total_rank + 1; ++power) alpha_power *= alpha;
        const Real coefficient = (pair_count % 2 == 0 ? Real{1} : -Real{1}) *
                                 std::ldexp(Real{2}, static_cast<int>(pair_count)) * alpha_power *
                                 std::numbers::inv_sqrtpi_v<Real> /
                                 static_cast<Real>(total_rank + 1);

        for (std::size_t output = 0; output < symmetric_component_count<FieldRank>; ++output)
        {
            const auto output_indices = canonical_symmetric_indices<FieldRank>(output);
            for (std::size_t packed = 0; packed < symmetric_component_count<SourceRank>; ++packed)
            {
                const auto source_indices = canonical_symmetric_indices<SourceRank>(packed);
                std::array<std::size_t, total_rank> indices{};
                for (std::size_t index = 0; index < FieldRank; ++index)
                    indices[index] = output_indices[index];
                for (std::size_t index = 0; index < SourceRank; ++index)
                    indices[FieldRank + index] = source_indices[index];
                std::array<bool, total_rank> used{};
                const Real                   pairings =
                    libewald::detail::count_complete_delta_pairings<total_rank, Real>(indices,
                                                                                      used);
                result.data()[output * symmetric_component_count<SourceRank> + packed] =
                    sign * coefficient * pairings *
                    static_cast<Real>(symmetric_multiplicity<SourceRank>(packed));
            }
        }
    }
    return result;
}

/** @brief Transform a packed symmetric operator directly into tesseral components. */
template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real>
LIBEWALD_HOST_DEVICE auto tesseral_from_packed_operator(
    const PackedSymmetricOperator<FieldRank, SourceRank, Real>& packed)
    -> TesseralOperator<FieldRank, SourceRank, Real>
{
    using Result = TesseralOperator<FieldRank, SourceRank, Real>;
    Result                result{};
    constexpr std::size_t basis_count  = SourceRank == 0 ? 1 : 2 * SourceRank + 1;
    constexpr auto        coefficients = tesseral_basis_coefficients<SourceRank, Real>();
    for (std::size_t output = 0; output < symmetric_component_count<FieldRank>; ++output)
        for (std::size_t component = 0; component < symmetric_component_count<SourceRank>;
             ++component)
        {
            for (std::size_t basis = 0; basis < basis_count; ++basis)
                result.data()[output * basis_count + basis] +=
                    packed.data()[output * symmetric_component_count<SourceRank> + component] *
                    coefficients[component * basis_count + basis];
        }
    return result;
}

template <std::size_t         FieldRank,
          std::size_t         SourceRank,
          std::size_t         MaximumRank,
          std::floating_point Real>
LIBEWALD_HOST_DEVICE auto tesseral_short_range_operator(
    const ShortRangePreparation<MaximumRank, Real>& prepared, Real sign)
    -> TesseralOperator<FieldRank, SourceRank, Real>
{
    TesseralOperator<FieldRank, SourceRank, Real> result;
    constexpr std::size_t basis_count    = SourceRank == 0 ? 1 : 2 * SourceRank + 1;
    constexpr auto        coefficients   = tesseral_basis_coefficients<SourceRank, Real>();
    constexpr auto        indices        = packed_derivative_indices<FieldRank, SourceRank>();
    constexpr auto        multiplicities = packed_source_multiplicities<SourceRank, Real>();
    const auto            derivatives    = unique_short_range_derivatives<FieldRank + SourceRank>(
        prepared, std::make_index_sequence<symmetric_component_count<FieldRank + SourceRank>>{});
    // Retain the fused transform: only the unique derivatives, not a second
    // field/source operator, need temporary storage.
    for (std::size_t output = 0; output < symmetric_component_count<FieldRank>; ++output)
        for (std::size_t source = 0; source < symmetric_component_count<SourceRank>; ++source)
        {
            const Real value =
                sign * multiplicities[source] *
                derivatives[indices[output * symmetric_component_count<SourceRank> + source]];
            for (std::size_t basis = 0; basis < basis_count; ++basis)
                result.data()[output * basis_count + basis] +=
                    value * coefficients[source * basis_count + basis];
        }
    return result;
}

template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real>
LIBEWALD_HOST_DEVICE auto tesseral_short_range_operator(Real                   alpha,
                                                        const Tensor<Real, 3>& displacement,
                                                        Real                   sign)
    -> TesseralOperator<FieldRank, SourceRank, Real>
{
    return tesseral_short_range_operator<FieldRank, SourceRank>(
        prepare_short_range<FieldRank + SourceRank>(alpha, displacement), sign);
}

template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real>
LIBEWALD_HOST_DEVICE auto tesseral_reciprocal_operator(const Tensor<Real, 3>& wavevector,
                                                       Real                   prefactor)
    -> TesseralOperator<FieldRank, SourceRank, Real>
{
    return tesseral_from_packed_operator<FieldRank, SourceRank, Real>(
        packed_reciprocal_operator<FieldRank, SourceRank>(wavevector, prefactor));
}

template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real>
LIBEWALD_HOST_DEVICE auto packed_short_range_strain_operator(
    Real alpha, const Tensor<Real, 3>& displacement, std::size_t row, std::size_t column, Real sign)
    -> PackedSymmetricOperator<FieldRank, SourceRank, Real>
{
    using Result = PackedSymmetricOperator<FieldRank, SourceRank, Real>;
    Result result{};
    for (std::size_t output = 0; output < symmetric_component_count<FieldRank>; ++output)
    {
        const auto output_indices = canonical_symmetric_indices<FieldRank>(output);
        for (std::size_t packed = 0; packed < symmetric_component_count<SourceRank>; ++packed)
        {
            const auto source_indices = canonical_symmetric_indices<SourceRank>(packed);
            std::array<std::size_t, FieldRank + SourceRank + 1> indices{};
            for (std::size_t i = 0; i < FieldRank; ++i) indices[i] = output_indices[i];
            for (std::size_t i = 0; i < SourceRank; ++i) indices[FieldRank + i] = source_indices[i];
            indices[FieldRank + SourceRank] = row;
            result.data()[output * symmetric_component_count<SourceRank> + packed] =
                sign * displacement(column) *
                static_cast<Real>(symmetric_multiplicity<SourceRank>(packed)) *
                libewald::detail::short_range_cartesian_component<FieldRank + SourceRank + 1>(
                    alpha, displacement, indices);
        }
    }
    return result;
}

template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real>
LIBEWALD_HOST_DEVICE auto tesseral_short_range_strain_operator(
    Real alpha, const Tensor<Real, 3>& displacement, std::size_t row, std::size_t column, Real sign)
    -> TesseralOperator<FieldRank, SourceRank, Real>
{
    return tesseral_from_packed_operator<FieldRank, SourceRank, Real>(
        packed_short_range_strain_operator<FieldRank, SourceRank>(
            alpha, displacement, row, column, sign));
}

template <std::size_t FieldRank, std::size_t SourceRank, libewald::detail::TensorArgument Full>
LIBEWALD_HOST_DEVICE auto pack_symmetric_operator(const Full& full)
    -> PackedSymmetricOperator<FieldRank,
                               SourceRank,
                               typename std::remove_cvref_t<Full>::value_type>
{
    using Real   = typename std::remove_cvref_t<Full>::value_type;
    using Result = PackedSymmetricOperator<FieldRank, SourceRank, Real>;
    Result                result{};
    constexpr std::size_t full_source_size =
        libewald::detail::CartesianTensor<SourceRank, Real>::size;
    for (std::size_t output = 0; output < symmetric_component_count<FieldRank>; ++output)
        for (std::size_t packed = 0; packed < symmetric_component_count<SourceRank>; ++packed)
        {
            const auto  indices = canonical_symmetric_indices<SourceRank>(packed);
            std::size_t linear  = 0;
            for (const auto axis : indices) linear = 3 * linear + axis;
            result.data()[output * symmetric_component_count<SourceRank> + packed] =
                full.data()[canonical_cartesian_offset<FieldRank>(output) * full_source_size +
                            linear] *
                static_cast<Real>(symmetric_multiplicity<SourceRank>(packed));
        }
    return result;
}

template <std::size_t FieldRank, std::size_t SourceRank, libewald::detail::TensorArgument Full>
LIBEWALD_HOST_DEVICE auto pack_tesseral_operator(const Full& full)
    -> TesseralOperator<FieldRank, SourceRank, typename std::remove_cvref_t<Full>::value_type>
{
    using Real   = typename std::remove_cvref_t<Full>::value_type;
    using Result = TesseralOperator<FieldRank, SourceRank, Real>;
    Result                result{};
    constexpr std::size_t basis_count = SourceRank == 0 ? 1 : 2 * SourceRank + 1;
    constexpr std::size_t full_source_size =
        libewald::detail::CartesianTensor<SourceRank, Real>::size;
    for (std::size_t output = 0; output < symmetric_component_count<FieldRank>; ++output)
        for (std::size_t packed = 0; packed < symmetric_component_count<SourceRank>; ++packed)
        {
            const auto  indices = canonical_symmetric_indices<SourceRank>(packed);
            std::size_t linear  = 0;
            for (const auto axis : indices) linear = 3 * linear + axis;
            const Real value =
                full.data()[canonical_cartesian_offset<FieldRank>(output) * full_source_size +
                            linear] *
                static_cast<Real>(symmetric_multiplicity<SourceRank>(packed));
            for (std::size_t basis = 0; basis < basis_count; ++basis)
                result.data()[output * basis_count + basis] +=
                    value * tesseral_basis_coefficient<SourceRank, Real>(indices, basis);
        }
    return result;
}

template <std::size_t                      FieldRank,
          std::size_t                      SourceRank,
          libewald::detail::TensorArgument Operator,
          libewald::detail::TensorArgument Source,
          libewald::detail::TensorArgument Result>
LIBEWALD_HOST_DEVICE Result
contract_packed_operator(const Operator&                                            op,
                         const Source&                                              source,
                         const libewald::TensorContractionLayout<Operator, Source>& layout)
{
    Result                result{};
    constexpr std::size_t packed_count =
        SourceRank == 0 ? 1 : symmetric_component_count<SourceRank>;
    for (std::size_t output = 0; output < Result::size; ++output)
        for (std::size_t packed = 0; packed < packed_count; ++packed)
            result.data()[output] +=
                op.data()[layout.operator_offsets[output * packed_count + packed]] *
                source.data()[layout.source_offsets[packed]];
    return result;
}

template <std::size_t                      FieldRank,
          std::size_t                      SourceRank,
          libewald::detail::TensorArgument Operator,
          libewald::detail::TensorArgument Source,
          libewald::detail::TensorArgument Result>
LIBEWALD_HOST_DEVICE Result contract_packed_operator(const Operator& op, const Source& source)
{
    return contract_packed_operator<FieldRank, SourceRank, Operator, Source, Result>(
        op, source, libewald::make_contraction_layout(op, source));
}

template <std::size_t                      FieldRank,
          std::size_t                      SourceRank,
          libewald::detail::TensorArgument Operator,
          libewald::detail::TensorArgument Source,
          libewald::detail::TensorArgument Result>
LIBEWALD_HOST_DEVICE Result
contract_tesseral_operator(const Operator&                                            op,
                           const Source&                                              source,
                           const libewald::TensorContractionLayout<Operator, Source>& layout)
{
    Result                result{};
    constexpr std::size_t component_count = SourceRank == 0 ? 1 : 2 * SourceRank + 1;
    for (std::size_t output = 0; output < Result::size; ++output)
        for (std::size_t component = 0; component < component_count; ++component)
            result.data()[output] +=
                op.data()[layout.operator_offsets[output * component_count + component]] *
                source.data()[layout.source_offsets[component]];
    return result;
}

template <std::size_t                      FieldRank,
          std::size_t                      SourceRank,
          libewald::detail::TensorArgument Operator,
          libewald::detail::TensorArgument Source,
          libewald::detail::TensorArgument Result>
LIBEWALD_HOST_DEVICE Result contract_tesseral_operator(const Operator& op, const Source& source)
{
    return contract_tesseral_operator<FieldRank, SourceRank, Operator, Source, Result>(
        op, source, libewald::make_contraction_layout(op, source));
}

template <libewald::detail::TensorArgument Source>
LIBEWALD_HOST_DEVICE auto component(const Source& source, std::size_t index) noexcept ->
    typename std::remove_cvref_t<Source>::value_type
{
    const auto offsets = libewald::detail::logical_offsets<0, Source::rank>(source);
    return source.data()[offsets[index]];
}

template <std::size_t Rank, libewald::detail::TensorArgument Source>
LIBEWALD_HOST_DEVICE auto expand_symmetric(const Source& source)
    -> libewald::detail::CartesianTensor<Rank, typename std::remove_cvref_t<Source>::value_type>
{
    using Real = typename std::remove_cvref_t<Source>::value_type;
    using Full = libewald::detail::CartesianTensor<Rank, Real>;
    Full result{};
    for (std::size_t component_index = 0; component_index < Full::size; ++component_index)
    {
        result.data()[component_index] = component(source, symmetric_index<Rank>(component_index));
    }
    return result;
}

template <std::size_t Rank, libewald::detail::TensorArgument Source>
LIBEWALD_HOST_DEVICE auto expand_tesseral(const Source& source)
    -> libewald::detail::CartesianTensor<Rank, typename std::remove_cvref_t<Source>::value_type>
{
    using Real = typename std::remove_cvref_t<Source>::value_type;
    using Full = libewald::detail::CartesianTensor<Rank, Real>;
    Full result{};
    for (std::size_t full = 0; full < Full::size; ++full)
    {
        const auto indices = libewald::detail::cartesian_indices<Rank>(full);
        for (std::size_t basis = 0; basis < 2 * Rank + 1; ++basis)
            result.data()[full] +=
                tesseral_basis_coefficient<Rank, Real>(indices, basis) * component(source, basis);
    }
    return result;
}
}  // namespace detail

/// @brief Number of independent components in a symmetric Cartesian rank.
template <std::size_t Rank>
inline constexpr std::size_t symmetric_component_count = detail::symmetric_component_count<Rank>;

/// @brief Packed source type containing one value per unordered Cartesian index tuple.
template <std::size_t Rank, std::floating_point Real = double>
using SymmetricSource = typename detail::symmetric_source<Rank, Real>::type;

/// @brief Real tesseral source type with ``2 * Rank + 1`` components.
template <std::size_t Rank, std::floating_point Real = double>
using TesseralSource = typename detail::tesseral_source<Rank, Real>::type;

/// @brief Operator with one packed symmetric field axis and one packed symmetric source axis.
template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real = double>
using PackedSymmetricOperator = detail::PackedSymmetricOperator<FieldRank, SourceRank, Real>;

/// @brief Operator with one packed symmetric field axis and one real tesseral source axis.
template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real = double>
using TesseralOperator = detail::TesseralOperator<FieldRank, SourceRank, Real>;

using detail::contract_packed_operator;
using detail::contract_tesseral_operator;
using detail::pack_symmetric_operator;
using detail::pack_tesseral_operator;
using detail::packed_reciprocal_operator;
using detail::packed_reciprocal_strain_operator;
using detail::packed_self_operator;
using detail::packed_short_range_operator;
using detail::packed_short_range_strain_operator;
using detail::tesseral_from_packed_operator;
using detail::tesseral_reciprocal_operator;
using detail::tesseral_short_range_operator;
using detail::tesseral_short_range_strain_operator;

/** @brief Fuse a dense packed strain matrix with complex source/target coefficients.
 * Source multiplicities already belong to the matrix; targets are preweighted.
 * Form Re(conj(T) S) or Re(conj(T) i S) once and reuse across all nine strains.
 */
template <std::size_t FieldComponents,
          std::size_t SourceComponents,
          class Operator,
          class Source,
          class Target>
LIBEWALD_HOST_DEVICE auto contract_strain_bilinear(
    const Operator& op, const Source& sr, const Source& si, const Target& tr, const Target& ti)
{
    using Real = typename Source::value_type;
    Tensor<Real, 3, 3> result;
    const auto         apply = [&](const auto& matrices, bool imaginary)
    {
        std::array<Real, FieldComponents * SourceComponents> products;
        for (std::size_t c = 0; c < FieldComponents; ++c)
            for (std::size_t s = 0; s < SourceComponents; ++s)
                products[c * SourceComponents + s] =
                    imaginary ? ti.data()[c] * sr.data()[s] - tr.data()[c] * si.data()[s]
                              : tr.data()[c] * sr.data()[s] + ti.data()[c] * si.data()[s];
        for (std::size_t ab = 0; ab < 9; ++ab)
            for (std::size_t p = 0; p < products.size(); ++p)
                result.data()[ab] += matrices.components[ab].data()[p] * products[p];
    };
    if constexpr (libewald::detail::SplitComplexOperatorType<Operator>)
    {
        if constexpr (Operator::has_real_part) apply(op.real, false);
        if constexpr (Operator::has_imaginary_part) apply(op.imaginary, true);
    }
    else
        apply(op, false);
    return result;
}

/// @brief Expand a packed symmetric source into its redundant Cartesian tensor.
template <std::size_t Rank, libewald::detail::TensorArgument Source>
LIBEWALD_HOST_DEVICE auto expand_symmetric(const Source& source)
{
    return detail::expand_symmetric<Rank>(source);
}

/// @brief Expand an orthonormal real tesseral source into a Cartesian tensor.
template <std::size_t Rank, libewald::detail::TensorArgument Source>
LIBEWALD_HOST_DEVICE auto expand_tesseral(const Source& source)
{
    return detail::expand_tesseral<Rank>(source);
}

/// @brief Pack one component from a symmetric Cartesian tensor.
template <std::size_t Rank, libewald::detail::TensorArgument Full>
LIBEWALD_HOST_DEVICE auto pack_symmetric(const Full& source)
    -> SymmetricSource<Rank, typename Full::value_type>
{
    using Result = SymmetricSource<Rank, typename Full::value_type>;
    Result result{};
    for (std::size_t packed = 0; packed < Result::size; ++packed)
    {
        for (std::size_t full = 0; full < Full::size; ++full)
        {
            if (detail::symmetric_index<Rank>(full) == packed)
            {
                result.data()[packed] = detail::component(source, full);
                break;
            }
        }
    }
    return result;
}

/// @brief Pack a Cartesian rank tensor in the real tesseral basis.
template <std::size_t Rank, libewald::detail::TensorArgument Full>
LIBEWALD_HOST_DEVICE auto pack_tesseral(const Full& source)
    -> TesseralSource<Rank, typename Full::value_type>
{
    using Real   = typename Full::value_type;
    using Result = TesseralSource<Rank, Real>;
    Result result{};
    for (std::size_t full = 0; full < Full::size; ++full)
    {
        const auto indices = libewald::detail::cartesian_indices<Rank>(full);
        for (std::size_t basis = 0; basis < 2 * Rank + 1; ++basis)
            result.data()[basis] += detail::tesseral_basis_coefficient<Rank, Real>(indices, basis) *
                                    detail::component(source, full);
    }
    return result;
}
}  // namespace libewald::multipole
