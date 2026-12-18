#pragma once

/**
 * @file core/slab_padding.hpp
 * @brief Automatic normal-direction vacuum padding for slab calculations.
 */

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/core/periodic_cell.hpp>
#include <libewald/core/tensor_operations.hpp>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace libewald
{
/** @brief Cell and translated positions returned by ``pad_slab``. */
template <std::floating_point Real = double>
struct SlabPaddingResult
{
    PeriodicCell<Real>   cell;
    TensorField<Real, 3> positions;
};

/**
 * @brief Ensure symmetric vacuum padding around a set of slab positions.
 *
 * The first two lattice vectors define the periodic slab plane. The third
 * vector's in-plane component is preserved while its normal component is
 * enlarged as needed. Positions are translated as a group so that the
 * occupied normal interval is centered in the resulting cell. Existing cells
 * are never shrunk.
 *
 * The returned positions are copies; caller-owned input storage is unchanged.
 * ``vacuum_each_side`` is a minimum distance on each side of the occupied
 * position interval. A zero normal derives it from ``a0 x a1``. A supplied
 * normal must be parallel or antiparallel to that plane normal.
 *
 * @param cell Original three-dimensional periodic cell.
 * @param positions Cartesian particle positions.
 * @param vacuum_each_side Minimum vacuum thickness on each side of the slab.
 * @param normal Optional physical slab normal; zero selects the derived normal.
 * @return Padded cell and translated position field.
 * @throws std::invalid_argument If the positions are empty, the padding is
 * negative/non-finite, the normal is invalid, or the normal is not perpendicular
 * to the periodic plane.
 * @throws std::overflow_error If the requested padded height is not finite.
 */
template <std::floating_point Real, class PositionScalar>
    requires std::same_as<std::remove_cv_t<PositionScalar>, Real>
[[nodiscard]] inline SlabPaddingResult<Real> pad_slab(
    const PeriodicCell<Real>&                 cell,
    const TensorFieldView<PositionScalar, 3>& positions,
    std::type_identity_t<Real>                vacuum_each_side,
    const Tensor<Real, 3>&                    normal = Tensor<Real, 3>{})
{
    if (positions.empty())
        throw std::invalid_argument("Slab padding requires at least one position");
    if (!(vacuum_each_side >= Real{0}) || !std::isfinite(vacuum_each_side))
        throw std::invalid_argument("Slab vacuum padding must be finite and nonnegative");

    Tensor<Real, 3> first, second, third;
    for (std::size_t component = 0; component < 3; ++component)
    {
        first(component)  = cell.lattice()(component, 0);
        second(component) = cell.lattice()(component, 1);
        third(component)  = cell.lattice()(component, 2);
    }

    const auto plane_vector = tensor_cross(first, second);
    const Real plane_area   = tensor_norm(plane_vector);
    if (!(plane_area > Real{0}) || !std::isfinite(plane_area))
        throw std::invalid_argument("Slab periodic-plane vectors must be independent");

    Tensor<Real, 3> selected_normal = normal;
    const Real      requested_norm  = tensor_norm(selected_normal);
    if (requested_norm == Real{0})
        selected_normal = plane_vector;
    else if (!tensor_all_finite(selected_normal) || !std::isfinite(requested_norm) ||
             requested_norm <= Real{0})
        throw std::invalid_argument("Slab normal must be finite and nonzero");

    const Real selected_norm = tensor_norm(selected_normal);
    if (!tensor_all_finite(selected_normal) || !std::isfinite(selected_norm) ||
        selected_norm <= Real{0})
        throw std::invalid_argument("Slab normal must be finite and nonzero");
    selected_normal = tensor_scale(selected_normal, Real{1} / selected_norm);

    const auto plane_normal        = tensor_scale(plane_vector, Real{1} / plane_area);
    const Real alignment           = std::abs(tensor_dot(selected_normal, plane_normal));
    const Real alignment_tolerance = Real{64} * std::sqrt(std::numeric_limits<Real>::epsilon());
    if (!std::isfinite(alignment) || alignment < Real{1} - alignment_tolerance)
        throw std::invalid_argument("Slab normal must be perpendicular to the periodic plane");

    const Real signed_height = tensor_dot(third, selected_normal);
    const Real old_height    = std::abs(signed_height);
    if (!std::isfinite(signed_height) || !(old_height > Real{0}))
        throw std::invalid_argument("Slab cell has no finite normal period");

    // Keep the skew of the third lattice vector, changing only its normal
    // component. The sign preserves the original lattice orientation.
    const Real orientation = signed_height >= Real{0} ? Real{1} : Real{-1};
    const auto axis        = tensor_scale(selected_normal, orientation);
    const auto in_plane_third =
        tensor_subtract(third, tensor_scale(selected_normal, signed_height));

    Real minimum = std::numeric_limits<Real>::infinity();
    Real maximum = -std::numeric_limits<Real>::infinity();
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        const auto position = positions[particle];
        for (std::size_t component = 0; component < 3; ++component)
            if (!std::isfinite(position(component)))
                throw std::invalid_argument("Slab positions must be finite");
        const Real projection = tensor_dot(axis, position);
        minimum               = std::min(minimum, projection);
        maximum               = std::max(maximum, projection);
    }

    const Real occupied_height = maximum - minimum;
    const Real required_height = occupied_height + Real{2} * vacuum_each_side;
    if (!std::isfinite(occupied_height) || !std::isfinite(required_height))
        throw std::overflow_error("Requested slab padding exceeds the representable cell height");
    const Real padded_height = std::max(old_height, required_height);

    auto       padded_lattice = cell.lattice();
    const auto padded_third   = tensor_add(in_plane_third, tensor_scale(axis, padded_height));
    for (std::size_t component = 0; component < 3; ++component)
        padded_lattice(component, 2) = padded_third(component);

    const Real target_min = (padded_height - occupied_height) / Real{2};
    const Real shift_size = target_min - minimum;
    if (!std::isfinite(shift_size))
        throw std::overflow_error("Requested slab translation is not finite");
    const auto shift            = tensor_scale(axis, shift_size);
    auto       padded_positions = translated(positions, shift);

    return {PeriodicCell<Real>(padded_lattice), std::move(padded_positions)};
}

/** @brief Convenience overload for an owning position field. */
template <std::floating_point Real>
[[nodiscard]] inline SlabPaddingResult<Real> pad_slab(
    const PeriodicCell<Real>&   cell,
    const TensorField<Real, 3>& positions,
    std::type_identity_t<Real>  vacuum_each_side,
    const Tensor<Real, 3>&      normal = Tensor<Real, 3>{})
{
    return pad_slab(cell, positions.view(), vacuum_each_side, normal);
}
}  // namespace libewald
