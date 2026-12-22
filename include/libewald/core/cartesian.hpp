#pragma once

/** @file core/cartesian.hpp
 * @brief Public fixed-rank Cartesian tensor and view types.
 *
 * A rank-``R`` Cartesian tensor has ``R`` axes of extent three.  Rank zero is
 * represented by the scalar ``Tensor<T>``/``TensorView<T>`` specialization.
 * These aliases keep Cartesian representation in the core tensor layer so
 * kernels and callers use the same type.
 */

#include <cstddef>
#include <libewald/core/tensor.hpp>
#include <libewald/core/tensor_field.hpp>
#include <utility>

namespace libewald
{
namespace detail
{
template <class T, std::size_t... Axes>
auto cartesian_tensor_type(std::index_sequence<Axes...>)
    -> Tensor<T, (static_cast<void>(Axes), std::size_t{3})...>;

template <class T, std::size_t... Axes>
auto cartesian_tensor_view_type(std::index_sequence<Axes...>)
    -> TensorView<T, (static_cast<void>(Axes), std::size_t{3})...>;

template <class T, std::size_t... Axes>
auto cartesian_tensor_field_type(std::index_sequence<Axes...>)
    -> TensorField<T, (static_cast<void>(Axes), std::size_t{3})...>;

template <class T, std::size_t... Axes>
auto cartesian_tensor_field_view_type(std::index_sequence<Axes...>)
    -> TensorFieldView<T, (static_cast<void>(Axes), std::size_t{3})...>;
}  // namespace detail

/** @brief Owning rank-``Rank`` Cartesian tensor with extent three on every axis. */
template <std::size_t Rank, class Real = double>
using CartesianTensor =
    decltype(libewald::detail::cartesian_tensor_type<Real>(std::make_index_sequence<Rank>{}));

/** @brief Non-owning strided view of a rank-``Rank`` Cartesian tensor. */
template <std::size_t Rank, class Real = double>
using CartesianTensorView =
    decltype(libewald::detail::cartesian_tensor_view_type<Real>(std::make_index_sequence<Rank>{}));

/** @brief Owning runtime field of rank-``Rank`` Cartesian tensors. */
template <std::size_t Rank, class Real = double>
using CartesianTensorField =
    decltype(libewald::detail::cartesian_tensor_field_type<Real>(std::make_index_sequence<Rank>{}));

/** @brief Non-owning strided view of a runtime field of Cartesian tensors. */
template <std::size_t Rank, class Real = double>
using CartesianTensorFieldView = decltype(libewald::detail::cartesian_tensor_field_view_type<Real>(
    std::make_index_sequence<Rank>{}));
}  // namespace libewald
