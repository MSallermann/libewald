#pragma once

/**
 * @file core/lattice_vectors.hpp
 * @brief Real-space image and reciprocal-space vector generation.
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <libewald/core/periodic_cell.hpp>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace libewald
{

namespace detail
{
/// @brief Reject cutoffs that cannot define a finite spherical search region.
template <std::floating_point Real>
inline void validate_cutoff(Real cutoff)
{
    if (!(cutoff > Real{0}) || !std::isfinite(cutoff))
    {
        throw std::invalid_argument("Lattice-vector cutoff must be positive and finite");
    }
}

/// @brief Apply ceil to a finite bound and convert it without overflowing loops.
template <std::floating_point Real>
inline std::int64_t checked_ceil(Real value)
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
template <std::floating_point Real>
inline std::int64_t checked_floor(Real value)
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
template <std::floating_point Real>
LIBEWALD_HOST_DEVICE inline Real vector_norm(const Tensor<Real, 3>& vector) noexcept
{
    // The two-argument overload is also available in device code.
    return std::hypot(std::hypot(vector(0), vector(1)), vector(2));
}

/// @brief Form a Cartesian vector from integer coefficients and matrix columns.
template <std::floating_point Real>
inline Tensor<Real, 3> integer_combination(const Tensor<Real, 3, 3>& basis,
                                           std::int64_t              index_0,
                                           std::int64_t              index_1,
                                           std::int64_t              index_2) noexcept
{
    Tensor<Real, 3> result;
    for (std::size_t component = 0; component < 3; ++component)
    {
        result(component) = basis(component, 0) * static_cast<Real>(index_0) +
                            basis(component, 1) * static_cast<Real>(index_1) +
                            basis(component, 2) * static_cast<Real>(index_2);
    }
    return result;
}

/// @brief Shift a displacement into the centered fractional cell.
template <std::floating_point Real>
LIBEWALD_HOST_DEVICE inline Tensor<Real, 3> centered_displacement(
    const PeriodicCell<Real>& cell, const Tensor<Real, 3>& displacement) noexcept
{
    auto fractional = cell.cartesian_to_fractional(displacement);
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        fractional(axis) -= std::floor(fractional(axis) + Real{0.5});
    }
    return cell.fractional_to_cartesian(fractional);
}
// The callback returns true to stop searching (used by neighbor construction).
// Both prepared CPU and GPU paths use this exact periodic-image/cutoff logic.
template <std::floating_point Real, class Callback>
LIBEWALD_HOST_DEVICE bool visit_cached_images(const PeriodicCell<Real>& cell,
                                              const Tensor<Real, 3>&    displacement,
                                              const Tensor<Real, 3>*    translations,
                                              std::size_t               count,
                                              Real                      cutoff,
                                              const Callback&           callback)
{
    const auto centered = centered_displacement(cell, displacement);
    for (std::size_t image = 0; image < count; ++image)
    {
        auto vector = centered;
        for (std::size_t axis = 0; axis < 3; ++axis) vector(axis) += translations[image](axis);
        if (vector_norm(vector) <= cutoff && callback(vector)) return true;
    }
    return false;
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
template <std::floating_point Real, class Callback>
inline void for_each_real_space_vector(const PeriodicCell<Real>&  cell,
                                       const Tensor<Real, 3>&     displacement,
                                       std::type_identity_t<Real> cutoff,
                                       const Callback&            callback)
{
    detail::validate_cutoff(cutoff);

    const auto centered            = detail::centered_displacement(cell, displacement);
    const auto fractional_centered = cell.cartesian_to_fractional(centered);

    std::array<std::int64_t, 3> lower{};
    std::array<std::int64_t, 3> upper{};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const auto& inverse   = cell.inverse_lattice();
        const Real  dual_norm = std::hypot(inverse(axis, 0), inverse(axis, 1), inverse(axis, 2));
        const Real  coordinate_radius = cutoff * dual_norm;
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
template <std::floating_point Real>
[[nodiscard]] inline std::vector<Tensor<Real, 3>> real_space_lattice_translations(
    const PeriodicCell<Real>& cell, std::type_identity_t<Real> cutoff)
{
    detail::validate_cutoff(cutoff);

    std::array<std::int64_t, 3> lower{};
    std::array<std::int64_t, 3> upper{};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const auto& inverse   = cell.inverse_lattice();
        const Real  dual_norm = std::hypot(inverse(axis, 0), inverse(axis, 1), inverse(axis, 2));
        const Real  radius    = cutoff * dual_norm;
        // A centered fractional coordinate is in [-1/2, 1/2), so these are
        // the union of all per-displacement bounds used by the direct path.
        lower[axis] = detail::checked_ceil(-Real{0.5} - radius);
        upper[axis] = detail::checked_floor(Real{0.5} + radius);
    }

    std::vector<Tensor<Real, 3>> result;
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
template <std::floating_point Real, class Callback>
inline void for_each_cached_real_space_vector(const PeriodicCell<Real>&           cell,
                                              const Tensor<Real, 3>&              displacement,
                                              const std::vector<Tensor<Real, 3>>& translations,
                                              std::type_identity_t<Real>          cutoff,
                                              const Callback&                     callback)
{
    detail::validate_cutoff(cutoff);
    detail::visit_cached_images(cell,
                                displacement,
                                translations.data(),
                                translations.size(),
                                cutoff,
                                [&](const auto& vector)
                                {
                                    callback(vector);
                                    return false;
                                });
}

/**
 * @brief Generate periodic images of a pair displacement inside a cutoff.
 * @param cell Periodic cell defining the real-space lattice.
 * @param displacement Cartesian pair displacement; it need not already be wrapped.
 * @param cutoff Positive finite spherical real-space cutoff.
 * @return All vectors periodic-equivalent to ``displacement`` with norm no larger
 * than ``cutoff``.
 */
template <std::floating_point Real>
[[nodiscard]] inline std::vector<Tensor<Real, 3>> real_space_vectors(
    const PeriodicCell<Real>&  cell,
    const Tensor<Real, 3>&     displacement,
    std::type_identity_t<Real> cutoff)
{
    std::vector<Tensor<Real, 3>> result;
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
template <std::floating_point Real>
[[nodiscard]] inline std::vector<Tensor<Real, 3>> reciprocal_space_vectors(
    const PeriodicCell<Real>& cell, std::type_identity_t<Real> cutoff)
{
    detail::validate_cutoff(cutoff);

    std::array<std::int64_t, 3> bounds{};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const auto& lattice = cell.lattice();
        const Real  lattice_vector_norm =
            std::hypot(lattice(0, axis), lattice(1, axis), lattice(2, axis));
        bounds[axis] = detail::checked_ceil(lattice_vector_norm * cutoff /
                                            (Real{2} * std::numbers::pi_v<Real>));
    }

    std::vector<Tensor<Real, 3>> result;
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
