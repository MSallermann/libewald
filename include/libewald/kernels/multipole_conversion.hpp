#pragma once

/**
 * @file kernels/multipole_conversion.hpp
 * @brief Conversions between Cartesian, packed-symmetric, and tesseral moments.
 *
 * Representation conventions:
 * - Cartesian tensors have Rank axes of length three, in row-major order,
 *   with x=0, y=1, z=2. Rank zero is a scalar.
 * - Symmetric sources store (Rank+1)*(Rank+2)/2 ordinary tensor values in
 *   lexicographic order of nondecreasing index tuples: xx, xy, xz, yy, yz, zz
 *   at rank two. No permutation weights are stored in the source.
 * - Tesseral sources store 2*Rank+1 coefficients in the order
 *   m=0, 1c, 1s, 2c, 2s, ... . The basis tensors are symmetric and traceless,
 *   orthonormal under the full Cartesian (Frobenius) inner product, not the
 *   unweighted packed-component inner product or a unit-sphere integral.
 *   At rank one the basis order is z, x, y. At rank two its polynomials are
 *   (2*z*z-x*x-y*y)/sqrt(6), sqrt(2)*x*z, sqrt(2)*y*z,
 *   (x*x-y*y)/sqrt(2), sqrt(2)*x*y, where a polynomial is B_ij*r_i*r_j.
 *
 * Source conversion and operator conversion have different weighting rules.
 * Packed operators include source permutation multiplicities so that ordinary
 * matrix-vector multiplication reproduces a full Cartesian contraction. Field
 * rows remain unweighted symmetric Cartesian components, even for tesseral
 * sources; they are not projected onto a traceless basis.
 *
 * pack_symmetric() selects representatives and assumes symmetry; it does not
 * symmetrize. pack_tesseral() projects onto the symmetric-traceless subspace,
 * so a Cartesian-to-tesseral round trip generally discards information.
 * Rank-zero source aliases are Tensor<Real>, without a length-one axis.
 *
 * Moment conversion functions are device-callable. Internal coefficient
 * helpers prepare self and reciprocal strain maps in these layouts; source
 * multiplicities are included in those coefficients exactly once.
 * Kernel-specific signs and Fourier phases are supplied by their callers.
 */

#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/core/symmetric_cartesian.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/detail/multipole_helpers.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <limits>
#include <type_traits>
#include <utility>

namespace libewald::multipole
{
namespace detail
{
/**
 * @brief Compile-time binomial coefficient for small tensor dimensions.
 *
 * Packed index lookup uses this to count blocks of equivalent Cartesian tuples without
 * generating a list of them.
 *
 * @param n Size of the set from which k elements are chosen.
 * @param k Number of selected elements.
 * @return The integer n-choose-k value, or zero when k exceeds n.
 */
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

/// @brief Number of nondecreasing Cartesian index tuples of length Rank.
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

/**
 * @brief Count nondecreasing suffixes drawn from Cartesian axes [minimum, 2].
 *
 * Used to rank/unrank lexicographically ordered packed components.
 * @pre minimum is in [0, 2]. A zero-length suffix has one choice.
 *
 * symmetric_index() and canonical_symmetric_indices() use this block size to skip whole ranges
 * of canonical tuples.
 *
 * @param remaining Number of axis positions still to fill in the canonical tuple.
 * @param minimum Smallest allowed axis label, with x=0, y=1, z=2.
 * @return Number of allowed suffixes, including one for an empty suffix.
 */
LIBEWALD_HOST_DEVICE constexpr std::size_t combinations_from(std::size_t remaining,
                                                             std::size_t minimum) noexcept
{
    // Number of nondecreasing sequences of length `remaining` whose values
    // are selected from [minimum, 2]. This is evaluated in device code without
    // allocating a temporary list.
    return binomial(remaining + 2 - minimum, 2 - minimum);
}

/**
 * @brief Map a full row-major Cartesian offset to its packed symmetric component.
 *
 * Permutations of the same index tuple map to the same slot (xy and yx map
 * to slot 1 at rank two). Rank zero maps to slot zero.
 * @pre linear is less than 3^Rank.
 *
 * Packing and expansion need the same lookup so every Cartesian permutation reads or writes
 * the same stored symmetric value.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @param linear Zero-based logical row-major offset in a full Cartesian tensor.
 * @return Zero-based packed slot of the sorted Cartesian tuple.
 */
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

/**
 * @brief Decode a packed slot into its nondecreasing Cartesian index tuple.
 *
 * For rank two, slots 0 through 5 give xx, xy, xz, yy, yz, zz.
 * @pre packed is less than symmetric_component_count<Rank>.
 *
 * Operator builders need actual axis labels to evaluate derivatives and wavevector products
 * for each stored component. This is the inverse lookup for canonical representatives.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @param packed Zero-based component slot in canonical packed order.
 * @return Rank axis labels, sorted nondecreasingly; an empty array for rank zero.
 */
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

/**
 * @brief Cartesian offset of the canonical representative of a packed component.
 *
 * Operator packing uses this to read one representative field row from contiguous Cartesian
 * storage without expanding the packed layout.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @param packed Zero-based component slot in canonical packed order.
 * @return Row-major Cartesian offset of the canonical tuple; zero at rank zero.
 */
template <std::size_t Rank>
LIBEWALD_HOST_DEVICE constexpr std::size_t canonical_cartesian_offset(std::size_t packed) noexcept
{
    std::size_t result = 0;
    for (auto axis : canonical_symmetric_indices<Rank>(packed)) result = 3 * result + axis;
    return result;
}

/**
 * @brief Count full Cartesian entries represented by one packed component.
 *
 * For axis counts nx, ny, nz, the weight is Rank!/(nx!*ny!*nz!).
 * Rank-two weights are 1, 2, 2, 1, 2, 1; rank zero has weight one.
 * This weight belongs to operator columns, not packed source values.
 *
 * A packed contraction must count the Cartesian permutations omitted by compression. Builders
 * attach this factor to source columns so contraction itself is an ordinary dot product.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @param packed Zero-based component slot in canonical packed order.
 * @return Number of distinct permutations of the selected tuple.
 */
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

/**
 * @brief Evaluate a nonnegative double square root in constant or device code.
 *
 * Newton iteration stops at a fixed point or the iteration bound. Negative
 * inputs and NaN return NaN; zero and positive infinity are returned unchanged.
 *
 * Tesseral normalization tables must be constructible at compile time and usable on CUDA
 * devices without depending on a constexpr standard-library sqrt implementation.
 *
 * @param value Input to the square-root calculation.
 * @return An approximation to sqrt(value), with the exceptional cases described above.
 */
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

/**
 * @brief Compute n! in double precision for the small compile-time ranks used here.
 *
 * Returns one for n=0; large n can overflow and no overflow check is performed.
 *
 * Solid-harmonic coefficients and their normalization are factorial ratios; this small helper
 * keeps their construction available in constexpr/device code.
 *
 * @param n Nonnegative factorial order.
 * @return n! as a double, including one for n=0.
 */
LIBEWALD_HOST_DEVICE constexpr double factorial(std::size_t n) noexcept
{
    double result = 1.0;
    for (std::size_t i = 2; i <= n; ++i) result *= static_cast<double>(i);
    return result;
}

/**
 * @brief Return total!/(first!*second!*third!) for Cartesian axis counts.
 *
 * @pre first + second + third equals total. Uses double factorial arithmetic.
 *
 * The solid-harmonic expansion uses this both to expand powers of x*x+y*y+z*z and to convert
 * monomial coefficients to ordinary Cartesian tensor entries.
 *
 * @param total Sum of the three axis counts.
 * @param first Count assigned to the first axis or category.
 * @param second Count assigned to the second axis or category.
 * @param third Count assigned to the third axis or category.
 * @return The multinomial coefficient as a double.
 */
LIBEWALD_HOST_DEVICE constexpr double multinomial(std::size_t total,
                                                  std::size_t first,
                                                  std::size_t second,
                                                  std::size_t third) noexcept
{
    return factorial(total) / (factorial(first) * factorial(second) * factorial(third));
}

/**
 * @brief Unnormalized real solid-harmonic tensor component for an index tuple.
 *
 * Expand the real (cosine) or imaginary (sine) part of
 * (x+i*y)^m * sum_k a_k*z^(Rank-m-2*k)*(x*x+y*y+z*z)^k,
 * where a_k is the differentiated Legendre-polynomial coefficient below.
 * There is no additional Condon-Shortley (-1)^m phase. Divide the monomial
 * coefficient by its Cartesian permutation count to obtain a tensor entry.
 * tesseral_basis_coefficient() supplies the Frobenius normalization.
 * @pre indices contains Cartesian axes in [0, 2]; basis is in [0, 2*Rank].
 *
 * This constructs the harmonic basis for arbitrary compile-time ranks rather than maintaining
 * hand-written rank-specific conversion matrices. Normalization is deliberately deferred to
 * tesseral_basis_coefficient().
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @param indices Cartesian axis tuple selecting a tensor entry; each label is 0, 1, or 2.
 * @param basis Zero-based tesseral basis slot in m=0, 1c, 1s, 2c, 2s, ... order.
 * @return One unnormalized Cartesian entry of the selected basis tensor.
 */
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

/**
 * @brief Return the full Cartesian squared norm of an unnormalized basis tensor.
 *
 * The closed form is (2*Rank)!/(2^Rank*(Rank!)^2) times
 * (Rank+m)!/(Rank-m)!, with an extra factor 1/2 for m>0.
 * @pre basis is in [0, 2*Rank], ordered m=0, 1c, 1s, ... .
 *
 * Normalizing analytically avoids enumerating all 3^Rank Cartesian components just to measure
 * a basis tensor.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @param basis Zero-based tesseral basis slot in m=0, 1c, 1s, 2c, 2s, ... order.
 * @return Squared Frobenius norm used to normalize raw_tesseral_component().
 */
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

/**
 * @brief Coefficient of a tesseral source component in one canonical Cartesian component.
 *
 * Both moment conversion and operator conversion must use exactly the same basis entries; this
 * is their shared normalization step.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @tparam Real Scalar arithmetic type used by the returned coefficients or operator.
 * @param indices Cartesian axis tuple selecting a tensor entry; each label is 0, 1, or 2.
 * @param basis Zero-based tesseral basis slot in m=0, 1c, 1s, 2c, 2s, ... order.
 * @return The ordinary Cartesian entry B[indices,basis], without a permutation weight.
 */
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
 * The table stores B[component,basis] at component*(2*Rank+1)+basis.
 * B contains ordinary Cartesian basis entries, without permutation weights.
 * Expansion uses B directly; projection requires the full Cartesian inner
 * product, or equivalently a multiplicity-weighted packed inner product.
 *
 * Operator construction runs once per displacement or reciprocal mode. Keeping
 * these coefficients in a static table removes factorial and normalization work
 * from those hot paths while preserving the same device-callable representation.
 *
 * Packed operator builders reuse this constexpr table so factorials and normalization do not
 * run for every displacement or Fourier mode.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @tparam Real Scalar arithmetic type used by the returned coefficients or operator.
 * @return A component-major table with symmetric_component_count<Rank> rows and 2*Rank+1
 * columns.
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

// Cartesian and packed multipole kernels share one pair-local preparation layout.
template <std::size_t MaximumRank, class Real>
using ShortRangePreparation = libewald::detail::ShortRangePreparation<MaximumRank, Real>;
using libewald::detail::prepare_short_range;
using libewald::detail::radial_polynomial_coefficient;

using RadialPolynomialTerm = libewald::detail::ShortRangePolynomialTerm<double>;

/**
 * @brief Build the grouped chain-rule terms for one canonical Cartesian derivative.
 *
 * Component selects a packed rank-Rank derivative. Each term represents
 * coefficient*x^x*y^y*z^z*f^(radial_order)(s), with s=x*x+y*y+z*z.
 * Equal-axis pair counts determine the powers and radial derivative order.
 * @pre Component is less than symmetric_component_count<Rank>.
 *
 * This converts a Cartesian derivative into a small constexpr polynomial, replacing recursive
 * enumeration of derivative pairings during pair evaluation.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @tparam Component Zero-based packed Cartesian derivative component selected at compile time.
 * @return An array of monomial exponents, radial derivative orders, and coefficients.
 */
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
                terms[index++] = {{counts[0] - 2 * x, counts[1] - 2 * y, counts[2] - 2 * z},
                                  Rank - x - y - z,
                                  radial_polynomial_coefficient(counts[0], x) *
                                      radial_polynomial_coefficient(counts[1], y) *
                                      radial_polynomial_coefficient(counts[2], z)};
    return terms;
}

/**
 * @brief Evaluate one packed Cartesian derivative using a prepared radial function.
 *
 * Rank must not exceed MaximumRank. Component uses the canonical packed
 * ordering; the compile-time term list avoids runtime pairing enumeration.
 *
 * This is the runtime step after radial_polynomial_terms() has grouped the derivative algebra
 * at compile time.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @tparam Component Zero-based packed Cartesian derivative component selected at compile time.
 * @tparam MaximumRank Highest radial derivative order and coordinate power available in the
 * shared preparation.
 * @tparam Real Scalar arithmetic type used by the returned coefficients or operator.
 * @param prepared Radial derivatives and coordinate powers for the displacement being
 * evaluated; must cover the requested total derivative rank.
 * @return The requested Cartesian derivative value, without kernel sign or source
 * multiplicity.
 */
template <std::size_t Rank, std::size_t Component, std::size_t MaximumRank, class Real>
LIBEWALD_HOST_DEVICE Real
evaluate_radial_polynomial(const ShortRangePreparation<MaximumRank, Real>& prepared) noexcept
{
    static_assert(Rank <= MaximumRank);
    // Function-local constexpr arrays are also accessible in CUDA device code.
    constexpr auto terms = radial_polynomial_terms<Rank, Component>();
    Real           value = 0;
    for (const auto& term : terms) value += evaluate_short_range_polynomial_term(prepared, term);
    return value;
}

/**
 * @brief Evaluate the requested canonical derivatives of one total Cartesian rank.
 *
 * Callers supply the complete index sequence 0..symmetric_component_count<Rank>-1;
 * the returned array follows that sequence. Radial preparation is reused.
 *
 * Different field/source pairs can request the same combined derivative. Evaluating each
 * canonical component once lets operator builders reuse it across those pairs.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @tparam MaximumRank Highest radial derivative order and coordinate power available in the
 * shared preparation.
 * @tparam Real Scalar arithmetic type used by the returned coefficients or operator.
 * @tparam Component Pack of canonical component slots; callers pass the complete sequence in
 * increasing order.
 * @param prepared Radial derivatives and coordinate powers for the displacement being
 * evaluated; must cover the requested total derivative rank.
 * @par Unnamed sequence argument
 * The std::index_sequence carries Component... for compile-time expansion; it has no runtime
 * data.
 * @return An array of symmetric_component_count<Rank> unweighted Cartesian derivatives.
 */
template <std::size_t Rank, std::size_t MaximumRank, class Real, std::size_t... Component>
LIBEWALD_HOST_DEVICE auto unique_short_range_derivatives(
    const ShortRangePreparation<MaximumRank, Real>& prepared,
    std::index_sequence<Component...>) noexcept
{
    return std::array<Real, symmetric_component_count<Rank>>{
        evaluate_radial_polynomial<Rank, Component>(prepared)...};
}

/**
 * @brief Map each field/source slot to its unique combined Cartesian derivative.
 *
 * The operator has separate field and source axes, but commuting derivatives depend only on
 * their combined index counts. This table connects operator slots to the shared derivative
 * array.
 *
 * @tparam FieldRank Physical Cartesian rank of the output field; its independent components
 * form the operator rows.
 * @tparam SourceRank Physical multipole rank of the input moment; its chosen representation
 * forms the operator columns.
 * @return A row-major field/source table of indices into packed rank-(FieldRank+SourceRank)
 * derivatives.
 */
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

/**
 * @brief Build the source permutation weights in packed component order.
 *
 * The rank-zero array contains one. Values are cast to the operator scalar type.
 *
 * Packed builders reuse these constexpr weights instead of recounting source permutations for
 * every field row and pair.
 *
 * @tparam SourceRank Physical multipole rank of the input moment; its chosen representation
 * forms the operator columns.
 * @tparam Real Scalar arithmetic type used by the returned coefficients or operator.
 * @return One scalar weight per packed source component.
 */
template <std::size_t SourceRank, class Real>
LIBEWALD_HOST_DEVICE constexpr auto packed_source_multiplicities() noexcept
{
    std::array<Real, symmetric_component_count<SourceRank>> values{};
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<Real>(symmetric_multiplicity<SourceRank>(i));
    return values;
}

/**
 * @brief Differentiate a reciprocal operator under an affine cell deformation.
 *
 * For A=(I+epsilon), k transforms as A^(-T)*k. The returned (row,column)
 * strain derivative is -delta(row,column)*K - k(row)*dK/dk(column), including
 * the inverse-volume derivative but not multiplying by the inverse volume.
 * coefficient is the signed radial Fourier coefficient; radial_log_derivative
 * is defined by d(coefficient)/dk(j) = coefficient*radial_log_derivative*k(j).
 * For the Coulomb Ewald factor it is -1/(2*alpha^2)-2/|k|^2.
 * Source/target deformation and the energy-to-virial sign are handled elsewhere.
 * @pre row and column are Cartesian axes in [0, 2].
 *
 * Reciprocal stress needs the response of both the radial Fourier coefficient and every
 * wavevector factor to cell deformation. The volume term is included in this same operator
 * derivative.
 *
 * @tparam FieldRank Physical Cartesian rank of the output field; its independent components
 * form the operator rows.
 * @tparam SourceRank Physical multipole rank of the input moment; its chosen representation
 * forms the operator columns.
 * @tparam Real Scalar arithmetic type used by the returned coefficients or operator.
 * @param wavevector Cartesian reciprocal vector in inverse-length units; the caller handles
 * the zero mode separately.
 * @param row First strain index: the displaced coordinate axis in epsilon(row,column), in
 * [0,2].
 * @param column Second strain index: the coordinate feeding the affine displacement, in [0,2].
 * @param coefficient Signed radial Fourier coefficient evaluated at wavevector, without
 * Cartesian monomial factors or inverse-volume normalization.
 * @param radial_log_derivative Radial factor L defined by
 * d(coefficient)/dk(j)=coefficient*L*k(j); it has units of length squared.
 * @return The selected strain derivative matrix, with packed Cartesian field/source axes and
 * source multiplicities.
 */
template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real>
LIBEWALD_HOST_DEVICE auto packed_reciprocal_strain_coefficients(const Tensor<Real, 3>& wavevector,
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

/**
 * @brief Build derivatives of erf(alpha*r)/r at r=0, with source multiplicities.
 *
 * Odd total derivative ranks vanish. Even ranks use complete Kronecker-delta
 * pairings. sign supplies the kernel convention; this helper does not decide
 * whether the assembled Ewald evaluation adds or subtracts the self term.
 *
 * Ewald self correction requires the smooth long-range kernel at the origin, where the
 * singular short-range evaluator cannot be used. Isotropy reduces its derivatives to delta
 * pairings.
 *
 * @tparam FieldRank Physical Cartesian rank of the output field; its independent components
 * form the operator rows.
 * @tparam SourceRank Physical multipole rank of the input moment; its chosen representation
 * forms the operator columns.
 * @tparam Real Scalar arithmetic type used by the returned coefficients or operator.
 * @param alpha Ewald splitting parameter in inverse-length units for the smooth erf(alpha*r)/r
 * kernel.
 * @param sign Caller-supplied multiplicative kernel-convention factor (normally +1 or -1); no
 * rank-dependent sign is inferred here.
 * @return The signed, source-weighted self matrix; a zero matrix for odd total rank.
 */
template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real>
LIBEWALD_HOST_DEVICE auto packed_self_coefficients(Real alpha, Real sign)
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

/** @brief Transform only the source columns of a packed operator to tesseral components.
 * Computes K_tesseral[field,basis] = sum_component K_packed[field,component]
 * * B[component,basis]. The input already includes source multiplicities;
 * applying them again would double-count off-diagonal components.
 * Field rows keep their symmetric Cartesian layout, including traces.
 *
 * A packed Cartesian operator can be reused with tesseral sources by changing only its source
 * basis. This avoids expanding either the operator or the source to redundant Cartesian
 * storage.
 *
 * @tparam FieldRank Physical Cartesian rank of the output field; its independent components
 * form the operator rows.
 * @tparam SourceRank Physical multipole rank of the input moment; its chosen representation
 * forms the operator columns.
 * @tparam Real Scalar arithmetic type used by the returned coefficients or operator.
 * @param packed Packed Cartesian field/source matrix with source permutation multiplicities
 * already included.
 * @return An operator with the same packed field rows and 2*SourceRank+1 tesseral source
 * columns.
 */
template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real>
LIBEWALD_HOST_DEVICE auto tesseral_source_coefficients(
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

/**
 * @brief Read a logical row-major component while honoring a tensor view's strides.
 *
 * The scalar case has index zero. index must be within the logical tensor size.
 *
 * Conversions must read logical tensor entries rather than assume that a view is contiguous.
 * This centralizes the stride-aware offset lookup.
 *
 * @tparam Source Input tensor or view type supplying scalar values and dimensions.
 * @param source Tensor or view whose logical scalar entry is read; no representation-specific
 * weights are applied.
 * @param index Zero-based logical row-major component offset, not a physical storage offset.
 * @return The scalar at the requested logical offset.
 */
template <libewald::detail::TensorArgument Source>
LIBEWALD_HOST_DEVICE auto component(const Source& source, std::size_t index) noexcept ->
    typename std::remove_cvref_t<Source>::value_type
{
    const auto offsets = libewald::detail::logical_offsets<0, Source::rank>(source);
    return source.data()[offsets[index]];
}

/**
 * @brief Expand unweighted packed values into all Cartesian permutations.
 *
 * Source access respects tensor-view strides; the result is contiguous.
 *
 * Use this when an API or reference calculation requires full Cartesian storage; compressed
 * kernels themselves can consume packed sources directly.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @tparam Source Input tensor or view type supplying scalar values and dimensions.
 * @param source Unweighted canonical symmetric components, possibly supplied as a strided
 * view.
 * @return A contiguous Cartesian tensor with all permutations filled; a scalar at rank zero.
 */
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

/**
 * @brief Reconstruct a full symmetric-traceless tensor from tesseral coefficients.
 *
 * Sum the orthonormal basis tensors; source view strides are honored.
 *
 * This reconstructs Cartesian moments for interoperability or reference calculations. It
 * cannot recover traces discarded by a previous projection.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @tparam Source Input tensor or view type supplying scalar values and dimensions.
 * @param source Orthonormal tesseral coefficients in m=0, 1c, 1s, ... order, possibly a
 * strided view.
 * @return A contiguous symmetric-traceless Cartesian tensor; a scalar at rank zero.
 */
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

/// @brief Unweighted symmetric source values in canonical tuple order; scalar at rank zero.
template <std::size_t Rank, std::floating_point Real = double>
using SymmetricSource = typename detail::symmetric_source<Rank, Real>::type;

/// @brief Frobenius-orthonormal tesseral coefficients in m=0, 1c, 1s, ... order; scalar at rank
/// zero.
template <std::size_t Rank, std::floating_point Real = double>
using TesseralSource = typename detail::tesseral_source<Rank, Real>::type;

/// @brief Operator with one packed symmetric field axis and one packed symmetric source axis.
template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real = double>
using PackedSymmetricOperator = detail::PackedSymmetricOperator<FieldRank, SourceRank, Real>;

/// @brief Operator with one packed symmetric field axis and one real tesseral source axis.
template <std::size_t FieldRank, std::size_t SourceRank, std::floating_point Real = double>
using TesseralOperator = detail::TesseralOperator<FieldRank, SourceRank, Real>;

/**
 * @brief Expand a packed symmetric source into a full Cartesian tensor.
 *
 * Each ordinary source value is copied to all permutations, without scaling.
 * Rank zero returns a scalar. Strided source views are supported.
 * @pre source contains symmetric_component_count<Rank> logical components.
 *
 * Use this when an API or reference calculation requires full Cartesian storage; compressed
 * kernels themselves can consume packed sources directly.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @tparam Source Input tensor or view type supplying scalar values and dimensions.
 * @param source Unweighted canonical symmetric components, possibly supplied as a strided
 * view.
 * @return A contiguous Cartesian tensor with all permutations filled; a scalar at rank zero.
 */
template <std::size_t Rank, libewald::detail::TensorArgument Source>
LIBEWALD_HOST_DEVICE auto expand_symmetric(const Source& source)
{
    return detail::expand_symmetric<Rank>(source);
}

/**
 * @brief Reconstruct a symmetric-traceless Cartesian tensor from tesseral coefficients.
 *
 * The basis order and Frobenius normalization are specified in the file header.
 * Rank zero returns a scalar. Strided source views are supported.
 * @pre source contains 2*Rank+1 logical components.
 *
 * This reconstructs Cartesian moments for interoperability or reference calculations. It
 * cannot recover traces discarded by a previous projection.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @tparam Source Input tensor or view type supplying scalar values and dimensions.
 * @param source Orthonormal tesseral coefficients in m=0, 1c, 1s, ... order, possibly a
 * strided view.
 * @return A contiguous symmetric-traceless Cartesian tensor; a scalar at rank zero.
 */
template <std::size_t Rank, libewald::detail::TensorArgument Source>
LIBEWALD_HOST_DEVICE auto expand_tesseral(const Source& source)
{
    return detail::expand_tesseral<Rank>(source);
}

/** @brief Select one canonical component per Cartesian permutation class.
 *
 * For rank two, returns [xx, xy, xz, yy, yz, zz] without multiplicity weights.
 * The input is assumed symmetric: xy is selected, not averaged with yx.
 * No symmetry check or trace removal is performed. Input view strides are
 * honored; rank zero returns a scalar.
 * @pre source is a rank-Rank Cartesian tensor (each axis has length three).
 *
 * Use this to supply an existing symmetric Cartesian moment to a packed kernel without storing
 * its repeated permutations. It preserves traces, unlike tesseral packing.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @tparam Full Full Cartesian tensor or view type supplying scalar values and dimensions.
 * @param source Full Cartesian moment with Rank axes of length three;
 * see the symmetry/projection contract above.
 * @return A SymmetricSource with one ordinary value per canonical tuple; a scalar at rank
 * zero.
 */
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

/** @brief Project a Cartesian tensor onto the orthonormal tesseral basis.
 *
 * Each coefficient is the full Cartesian inner product sum_I B[basis,I]*M[I].
 * Thus expand_tesseral(pack_tesseral(M)) is the symmetric-traceless projection
 * of M, not a lossless conversion for general moments. For a symmetric rank-two
 * tensor this removes delta_ij*trace(M)/3. In contrast, packing an expanded
 * tesseral source recovers its coefficients up to roundoff.
 *
 * Basis order and normalization are specified in the file header. Input view
 * strides are honored; rank zero returns a scalar.
 * @pre source is a rank-Rank Cartesian tensor (each axis has length three).
 *
 * Use this to express a Cartesian moment in the harmonic source basis. This is a projection,
 * so callers must decide whether discarding its trace components is appropriate for their
 * kernel.
 *
 * @tparam Rank Physical Cartesian tensor or derivative rank, not the number of packed storage
 * axes.
 * @tparam Full Full Cartesian tensor or view type supplying scalar values and dimensions.
 * @param source Full Cartesian moment with Rank axes of length three;
 * see the symmetry/projection contract above.
 * @return A TesseralSource of Frobenius projection coefficients; a scalar at rank zero.
 */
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
