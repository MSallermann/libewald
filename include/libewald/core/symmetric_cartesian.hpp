#pragma once

/** @file core/symmetric_cartesian.hpp
 * @brief Packed symmetric Cartesian tensors, without a tracelessness constraint.
 */

#include <libewald/core/symmetric_tensor.hpp>

namespace libewald
{
/** @brief Lexicographic unordered Cartesian components (xx, xy, xz, yy, yz, zz).
 * Values are ordinary tensor components, without permutation multiplicities.
 * Tensor rank is distinct from the single storage axis of the packed value.
 */
/** @brief Packed canonical layout for a symmetric Cartesian tensor. */
template <std::size_t Rank>
using SymmetricCartesianLayout = SymmetricTensorLayout<Rank, 3>;

/** @brief One unweighted value per symmetric Cartesian component.
 * Use SymmetricCartesianLayout<Rank> to access full Cartesian indices.
 * The storage shape is one packed axis, including for rank zero.
 */
template <std::size_t Rank, class Real = double>
using SymmetricCartesianTensor = SymmetricTensor<Rank, 3, Real>;

/** @brief Non-owning strided view of a packed symmetric Cartesian tensor.
 *
 * The view has one packed storage axis.  Use
 * ``SymmetricCartesianLayout<Rank>::component_for(x, y, z)`` to address a
 * physical Cartesian component while preserving arbitrary storage strides.
 */
template <std::size_t Rank, class Real = double>
using SymmetricCartesianTensorView = SymmetricTensorView<Rank, 3, Real>;

/** @brief Owning runtime field of packed symmetric Cartesian tensors. */
template <std::size_t Rank, class Real = double>
using SymmetricCartesianTensorField = SymmetricTensorField<Rank, 3, Real>;

/** @brief Non-owning strided view of a field of packed symmetric Cartesian tensors. */
template <std::size_t Rank, class Real = double>
using SymmetricCartesianTensorFieldView = SymmetricTensorFieldView<Rank, 3, Real>;
}  // namespace libewald
