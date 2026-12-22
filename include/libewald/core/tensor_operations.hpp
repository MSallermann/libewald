#pragma once

/**
 * @file core/tensor_operations.hpp
 * @brief Three-vector arithmetic and tensor-field translations.
 *
 * Vector operations and in-place translation of borrowed field views are
 * callable on the host and device. Owning-field overloads and translated()
 * allocate or access host-owned storage and are host-only.
 */

#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/core/device.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/core/tensor_field.hpp>
#include <type_traits>

namespace libewald
{
namespace detail
{
template <class T, class = void>
struct IsTensorVector : std::false_type
{
};

template <class T>
struct IsTensorVector<T, std::enable_if_t<TensorArgument<T>>>
    : std::bool_constant<T::rank == 1 && T::extents[0] == 3>
{
};

template <class T>
concept TensorVector = IsTensorVector<std::remove_cvref_t<T>>::value;
}  // namespace detail

/** @brief Three-dimensional cross product for tensors and tensor views. */
template <libewald::detail::TensorVector Left, libewald::detail::TensorVector Right>
    requires std::same_as<typename std::remove_cvref_t<Left>::value_type,
                          typename std::remove_cvref_t<Right>::value_type>
[[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto tensor_cross(const Left&  left,
                                                               const Right& right) noexcept
{
    using Real = typename std::remove_cvref_t<Left>::value_type;
    Tensor<Real, 3> result;
    result(0) = left(1) * right(2) - left(2) * right(1);
    result(1) = left(2) * right(0) - left(0) * right(2);
    result(2) = left(0) * right(1) - left(1) * right(0);
    return result;
}

/** @brief Three-dimensional dot product for tensors and tensor views. */
template <libewald::detail::TensorVector Left, libewald::detail::TensorVector Right>
    requires std::same_as<typename std::remove_cvref_t<Left>::value_type,
                          typename std::remove_cvref_t<Right>::value_type>
[[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto tensor_dot(const Left&  left,
                                                             const Right& right) noexcept
{
    return left(0) * right(0) + left(1) * right(1) + left(2) * right(2);
}

/** @brief Componentwise scaling of a three-dimensional tensor or view. */
template <libewald::detail::TensorVector Vector>
[[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto tensor_scale(
    const Vector& vector, typename std::remove_cvref_t<Vector>::value_type factor) noexcept
{
    using Real = typename std::remove_cvref_t<Vector>::value_type;
    Tensor<Real, 3> result;
    for (std::size_t component = 0; component < 3; ++component)
        result(component) = factor * vector(component);
    return result;
}

/** @brief Componentwise addition of three-dimensional tensors or views. */
template <libewald::detail::TensorVector Left, libewald::detail::TensorVector Right>
    requires std::same_as<typename std::remove_cvref_t<Left>::value_type,
                          typename std::remove_cvref_t<Right>::value_type>
[[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto tensor_add(const Left&  left,
                                                             const Right& right) noexcept
{
    using Real = typename std::remove_cvref_t<Left>::value_type;
    Tensor<Real, 3> result;
    for (std::size_t component = 0; component < 3; ++component)
        result(component) = left(component) + right(component);
    return result;
}

/** @brief Componentwise subtraction of three-dimensional tensors or views. */
template <libewald::detail::TensorVector Left, libewald::detail::TensorVector Right>
    requires std::same_as<typename std::remove_cvref_t<Left>::value_type,
                          typename std::remove_cvref_t<Right>::value_type>
[[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto tensor_subtract(const Left&  left,
                                                                  const Right& right) noexcept
{
    using Real = typename std::remove_cvref_t<Left>::value_type;
    Tensor<Real, 3> result;
    for (std::size_t component = 0; component < 3; ++component)
        result(component) = left(component) - right(component);
    return result;
}

/** @brief Euclidean norm of a three-dimensional tensor or view. */
template <libewald::detail::TensorVector Vector>
[[nodiscard]] LIBEWALD_HOST_DEVICE inline auto tensor_norm(const Vector& vector) noexcept
{
    return std::sqrt(tensor_dot(vector, vector));
}

/** @brief Test whether every component of a three-dimensional tensor is finite. */
template <libewald::detail::TensorVector Vector>
[[nodiscard]] LIBEWALD_HOST_DEVICE inline bool tensor_all_finite(const Vector& vector) noexcept
{
    return std::isfinite(vector(0)) && std::isfinite(vector(1)) && std::isfinite(vector(2));
}

/**
 * @brief Translate every three-vector in a mutable tensor field view.
 * @param field Field to modify in place.
 * @param displacement Cartesian translation applied to every field entry.
 */
template <class Scalar, libewald::detail::TensorVector Vector>
    requires(
        !std::is_const_v<Scalar> &&
        std::same_as<std::remove_cv_t<Scalar>, typename std::remove_cvref_t<Vector>::value_type>)
LIBEWALD_HOST_DEVICE inline void translate(TensorFieldView<Scalar, 3> field,
                                           const Vector&              displacement) noexcept
{
    for (std::size_t entry = 0; entry < field.size(); ++entry)
        for (std::size_t component = 0; component < 3; ++component)
            field(entry, component) += displacement(component);
}

/**
 * @brief Return a translated owning copy of a three-vector field view.
 * @param field Source field; it is not modified.
 * @param displacement Cartesian translation applied to every copied entry.
 */
template <class Scalar, libewald::detail::TensorVector Vector>
    requires std::same_as<std::remove_cv_t<Scalar>,
                          typename std::remove_cvref_t<Vector>::value_type>
[[nodiscard]] inline TensorField<std::remove_cv_t<Scalar>, 3> translated(
    const TensorFieldView<Scalar, 3>& field, const Vector& displacement)
{
    using Real = std::remove_cv_t<Scalar>;
    TensorField<Real, 3> result(field.size());
    for (std::size_t entry = 0; entry < field.size(); ++entry)
        for (std::size_t component = 0; component < 3; ++component)
            result(entry, component) = field(entry, component) + displacement(component);
    return result;
}

/** @brief Translate an owning three-vector field in place. */
template <std::floating_point Real, libewald::detail::TensorVector Vector>
    requires std::same_as<Real, typename std::remove_cvref_t<Vector>::value_type>
inline void translate(TensorField<Real, 3>& field, const Vector& displacement)
{
    translate(field.view(), displacement);
}

/** @brief Return a translated owning copy of an owning three-vector field. */
template <std::floating_point Real, libewald::detail::TensorVector Vector>
    requires std::same_as<Real, typename std::remove_cvref_t<Vector>::value_type>
[[nodiscard]] inline TensorField<Real, 3> translated(const TensorField<Real, 3>& field,
                                                     const Vector&               displacement)
{
    return translated(field.view(), displacement);
}
}  // namespace libewald
