#pragma once

/**
 * @file lattice_vectors.hpp
 * @brief Real-space image and reciprocal-space vector generation.
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <libewald/periodic_cell.hpp>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace libewald
{

namespace detail
{
/// @brief Reject cutoffs that cannot define a finite spherical search region.
inline void validate_cutoff(double cutoff)
{
    if (!(cutoff > 0.0) || !std::isfinite(cutoff))
    {
        throw std::invalid_argument("Lattice-vector cutoff must be positive and finite");
    }
}

/// @brief Apply ceil to a finite bound and convert it without overflowing loops.
inline std::int64_t checked_ceil(double value)
{
    const long double rounded = std::ceil(static_cast<long double>(value));
    const long double maximum =
        static_cast<long double>(std::numeric_limits<std::int64_t>::max() - 1);
    const long double minimum =
        static_cast<long double>(std::numeric_limits<std::int64_t>::min() + 1);
    if (!std::isfinite(value) || rounded < minimum || rounded > maximum)
    {
        throw std::overflow_error("Lattice-vector index bound exceeds int64_t");
    }
    return static_cast<std::int64_t>(rounded);
}

/// @brief Apply floor to a finite bound and convert it without overflowing loops.
inline std::int64_t checked_floor(double value)
{
    const long double rounded = std::floor(static_cast<long double>(value));
    const long double maximum =
        static_cast<long double>(std::numeric_limits<std::int64_t>::max() - 1);
    const long double minimum =
        static_cast<long double>(std::numeric_limits<std::int64_t>::min() + 1);
    if (!std::isfinite(value) || rounded < minimum || rounded > maximum)
    {
        throw std::overflow_error("Lattice-vector index bound exceeds int64_t");
    }
    return static_cast<std::int64_t>(rounded);
}

/// @brief Return the Euclidean norm of a three-dimensional vector.
inline double vector_norm(const PeriodicCell::vector_type& vector) noexcept
{
    return std::hypot(vector(0), vector(1), vector(2));
}

/// @brief Form a Cartesian vector from integer coefficients and matrix columns.
inline PeriodicCell::vector_type integer_combination(const PeriodicCell::matrix_type& basis,
                                                     std::int64_t                     index_0,
                                                     std::int64_t                     index_1,
                                                     std::int64_t index_2) noexcept
{
    PeriodicCell::vector_type result;
    for (std::size_t component = 0; component < 3; ++component)
    {
        result(component) = basis(component, 0) * static_cast<double>(index_0) +
                            basis(component, 1) * static_cast<double>(index_1) +
                            basis(component, 2) * static_cast<double>(index_2);
    }
    return result;
}

/// @brief Shift a displacement into the centered fractional cell.
inline PeriodicCell::vector_type centered_displacement(
    const PeriodicCell& cell, const PeriodicCell::vector_type& displacement) noexcept
{
    auto fractional = cell.cartesian_to_fractional(displacement);
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        fractional(axis) -= std::floor(fractional(axis) + 0.5);
    }
    return cell.fractional_to_cartesian(fractional);
}
}  // namespace detail

/**
 * @brief Visit periodic images of a pair displacement inside a cutoff.
 * @tparam Callback Callable accepting a Cartesian image vector.
 * @param cell Periodic cell defining the real-space lattice.
 * @param displacement Cartesian pair displacement; it need not already be wrapped.
 * @param cutoff Positive finite spherical real-space cutoff.
 * @param callback Invoked once for each vector inside the cutoff.
 * @throws std::invalid_argument If the cutoff is not positive and finite.
 * @throws std::overflow_error If the required integer search bounds cannot be
 * represented by ``std::int64_t``.
 *
 * The returned vectors include the origin when ``displacement`` is equivalent
 * to zero. The caller decides whether that origin represents a self interaction
 * and should be omitted.
 */
template <class Callback>
inline void for_each_real_space_vector(const PeriodicCell&              cell,
                                       const PeriodicCell::vector_type& displacement,
                                       double                           cutoff,
                                       const Callback&                  callback)
{
    detail::validate_cutoff(cutoff);

    const auto centered            = detail::centered_displacement(cell, displacement);
    const auto fractional_centered = cell.cartesian_to_fractional(centered);

    std::array<std::int64_t, 3> lower{};
    std::array<std::int64_t, 3> upper{};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const auto&  inverse   = cell.inverse_lattice();
        const double dual_norm = std::hypot(inverse(axis, 0), inverse(axis, 1), inverse(axis, 2));
        const double coordinate_radius = cutoff * dual_norm;
        lower[axis] = detail::checked_ceil(-fractional_centered(axis) - coordinate_radius);
        upper[axis] = detail::checked_floor(-fractional_centered(axis) + coordinate_radius);
    }

    for (std::int64_t index_0 = lower[0]; index_0 <= upper[0]; ++index_0)
    {
        for (std::int64_t index_1 = lower[1]; index_1 <= upper[1]; ++index_1)
        {
            for (std::int64_t index_2 = lower[2]; index_2 <= upper[2]; ++index_2)
            {
                auto vector =
                    detail::integer_combination(cell.lattice(), index_0, index_1, index_2);
                for (std::size_t component = 0; component < 3; ++component)
                {
                    vector(component) += centered(component);
                }
                if (detail::vector_norm(vector) <= cutoff)
                {
                    callback(vector);
                }
            }
        }
    }
}

/**
 * @brief Generate candidate lattice translations for repeated real-space sums.
 * @param cell Periodic cell defining the real-space lattice.
 * @param cutoff Positive finite spherical real-space cutoff.
 * @return Lattice translations that cover every image of a displacement whose
 * centered fractional coordinates lie in ``[-1/2, 1/2)``. The caller must
 * still apply the spherical cutoff to the translated displacement.
 *
 * The bounds are independent of the particle positions. Building them once
 * avoids repeating the integer-bound calculation in every particle pair.
 */
[[nodiscard]] inline std::vector<PeriodicCell::vector_type> real_space_lattice_translations(
    const PeriodicCell& cell, double cutoff)
{
    detail::validate_cutoff(cutoff);

    std::array<std::int64_t, 3> lower{};
    std::array<std::int64_t, 3> upper{};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const auto&  inverse   = cell.inverse_lattice();
        const double dual_norm = std::hypot(inverse(axis, 0), inverse(axis, 1), inverse(axis, 2));
        const double radius    = cutoff * dual_norm;
        // A centered fractional coordinate is in [-1/2, 1/2), so these are
        // the union of all per-displacement bounds used by the direct path.
        lower[axis] = detail::checked_ceil(-0.5 - radius);
        upper[axis] = detail::checked_floor(0.5 + radius);
    }

    std::vector<PeriodicCell::vector_type> result;
    for (std::int64_t index_0 = lower[0]; index_0 <= upper[0]; ++index_0)
    {
        for (std::int64_t index_1 = lower[1]; index_1 <= upper[1]; ++index_1)
        {
            for (std::int64_t index_2 = lower[2]; index_2 <= upper[2]; ++index_2)
            {
                result.push_back(
                    detail::integer_combination(cell.lattice(), index_0, index_1, index_2));
            }
        }
    }
    return result;
}

/**
 * @brief Visit real-space images using precomputed lattice translations.
 * @tparam Callback Callable accepting a Cartesian image vector.
 * @param cell Periodic cell defining the real-space lattice.
 * @param displacement Cartesian pair displacement.
 * @param translations Candidate translations from
 * ``real_space_lattice_translations``.
 * @param cutoff Positive finite spherical real-space cutoff.
 * @param callback Invoked once for each vector inside the cutoff.
 *
 * This function is intended for prepared repeated evaluations. It performs
 * the position-dependent centering once, then only tests translated vectors
 * against the spherical cutoff.
 */
template <class Callback>
inline void for_each_cached_real_space_vector(
    const PeriodicCell&                           cell,
    const PeriodicCell::vector_type&              displacement,
    const std::vector<PeriodicCell::vector_type>& translations,
    double                                        cutoff,
    const Callback&                               callback)
{
    detail::validate_cutoff(cutoff);
    const auto centered = detail::centered_displacement(cell, displacement);
    for (const auto& translation : translations)
    {
        auto vector = centered;
        for (std::size_t component = 0; component < 3; ++component)
        {
            vector(component) += translation(component);
        }
        if (detail::vector_norm(vector) <= cutoff)
        {
            callback(vector);
        }
    }
}

/**
 * @brief Generate periodic images of a pair displacement inside a cutoff.
 * @param cell Periodic cell defining the real-space lattice.
 * @param displacement Cartesian pair displacement; it need not already be wrapped.
 * @param cutoff Positive finite spherical real-space cutoff.
 * @return All vectors periodic-equivalent to ``displacement`` with norm no larger
 * than ``cutoff``.
 */
[[nodiscard]] inline std::vector<PeriodicCell::vector_type> real_space_vectors(
    const PeriodicCell& cell, const PeriodicCell::vector_type& displacement, double cutoff)
{
    std::vector<PeriodicCell::vector_type> result;
    for_each_real_space_vector(
        cell, displacement, cutoff, [&result](const auto& vector) { result.push_back(vector); });
    return result;
}

/**
 * @brief Generate nonzero reciprocal lattice vectors inside a cutoff.
 * @param cell Periodic cell defining the reciprocal lattice.
 * @param cutoff Positive finite spherical reciprocal-space cutoff.
 * @return Every nonzero vector ``B * m`` with integer ``m`` and norm no larger
 * than ``cutoff``. Both members of each ``+k`` and ``-k`` pair are returned.
 * @throws std::invalid_argument If the cutoff is not positive and finite.
 * @throws std::overflow_error If the required integer search bounds cannot be
 * represented by ``std::int64_t``.
 */
[[nodiscard]] inline std::vector<PeriodicCell::vector_type> reciprocal_space_vectors(
    const PeriodicCell& cell, double cutoff)
{
    detail::validate_cutoff(cutoff);

    std::array<std::int64_t, 3> bounds{};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const auto&  lattice = cell.lattice();
        const double lattice_vector_norm =
            std::hypot(lattice(0, axis), lattice(1, axis), lattice(2, axis));
        bounds[axis] =
            detail::checked_ceil(lattice_vector_norm * cutoff / (2.0 * std::numbers::pi));
    }

    std::vector<PeriodicCell::vector_type> result;
    for (std::int64_t index_0 = -bounds[0]; index_0 <= bounds[0]; ++index_0)
    {
        for (std::int64_t index_1 = -bounds[1]; index_1 <= bounds[1]; ++index_1)
        {
            for (std::int64_t index_2 = -bounds[2]; index_2 <= bounds[2]; ++index_2)
            {
                if (index_0 == 0 && index_1 == 0 && index_2 == 0)
                {
                    continue;
                }
                auto vector = detail::integer_combination(
                    cell.reciprocal_lattice(), index_0, index_1, index_2);
                if (detail::vector_norm(vector) <= cutoff)
                {
                    result.push_back(vector);
                }
            }
        }
    }
    return result;
}

}  // namespace libewald
