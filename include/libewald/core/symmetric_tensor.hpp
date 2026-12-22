#pragma once

/** @file core/symmetric_tensor.hpp
 * @brief Public packed symmetric tensor values, views, and layouts.
 *
 * A symmetric tensor stores one value for each unordered tuple of Cartesian
 * axes.  ``SymmetricTensor<Rank, Dimension, T>`` therefore has
 * ``binomial(Rank + Dimension - 1, Rank)`` packed components.  The layout
 * maps physical axis counts to that storage without applying permutation
 * multiplicities.
 */

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <libewald/core/tensor.hpp>
#include <libewald/core/tensor_field.hpp>

namespace libewald
{
namespace detail
{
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
}  // namespace detail

/** @brief Packed canonical layout for a symmetric rank-``Rank`` tensor. */
template <std::size_t Rank, std::size_t Dimension>
struct SymmetricTensorLayout
{
    static_assert(Dimension > 0, "A symmetric tensor needs at least one dimension");

    static constexpr std::size_t tensor_rank = Rank;
    static constexpr std::size_t dimension   = Dimension;
    static constexpr std::size_t component_count =
        libewald::detail::binomial(Rank + Dimension - 1, Rank);

    /** @brief Number of full Cartesian components before symmetry is applied. */
    LIBEWALD_HOST_DEVICE static constexpr std::size_t cartesian_component_count() noexcept
    {
        std::size_t result = 1;
        for (std::size_t axis = 0; axis != Rank; ++axis) result *= Dimension;
        return result;
    }

    /**
     * @brief Packed index from counts of each physical axis.
     * @param counts Number of occurrences of each axis; their sum must equal Rank.
     * @return Canonical packed component index.
     *
     * Components are ordered lexicographically by nonincreasing counts of the
     * first axis, then the second, and so on. For three dimensions and rank two
     * this gives ``xx, xy, xz, yy, yz, zz``.
     */
    LIBEWALD_HOST_DEVICE static constexpr std::size_t component_for(
        const std::array<std::size_t, Dimension>& counts) noexcept
    {
        std::size_t sum = 0;
        for (const auto count : counts) sum += count;
        assert(sum == Rank);

        std::size_t result    = 0;
        std::size_t remaining = Rank;
        for (std::size_t axis = 0; axis + 1 < Dimension; ++axis)
        {
            for (std::size_t candidate = remaining; candidate > counts[axis]; --candidate)
            {
                const auto remaining_axes = Dimension - axis - 1;
                result += libewald::detail::binomial(remaining - candidate + remaining_axes - 1,
                                                     remaining_axes - 1);
            }
            remaining -= counts[axis];
        }
        return result;
    }

    /** @brief Packed index from one count for each physical axis. */
    template <std::integral... Indices>
        requires(sizeof...(Indices) == Dimension)
    LIBEWALD_HOST_DEVICE static constexpr std::size_t component_for(Indices... indices) noexcept
    {
        return component_for(
            std::array<std::size_t, Dimension>{static_cast<std::size_t>(indices)...});
    }

    /**
     * @brief Packed index for a row-major full Cartesian component.
     * @param linear Full Cartesian row-major index.
     */
    LIBEWALD_HOST_DEVICE static constexpr std::size_t from_cartesian(std::size_t linear) noexcept
    {
        assert(linear < cartesian_component_count());
        std::array<std::size_t, Dimension> counts{};
        for (std::size_t axis = 0; axis != Rank; ++axis)
        {
            ++counts[linear % Dimension];
            linear /= Dimension;
        }
        assert(linear == 0);
        return component_for(counts);
    }
};

/** @brief Owning packed symmetric rank-``Rank`` tensor in ``Dimension`` dimensions. */
template <std::size_t Rank, std::size_t Dimension, class Real = double>
using SymmetricTensor = Tensor<Real, SymmetricTensorLayout<Rank, Dimension>::component_count>;

/** @brief Non-owning strided view of a packed symmetric tensor. */
template <std::size_t Rank, std::size_t Dimension, class Real = double>
using SymmetricTensorView =
    TensorView<Real, SymmetricTensorLayout<Rank, Dimension>::component_count>;

/** @brief Owning runtime field of packed symmetric tensors. */
template <std::size_t Rank, std::size_t Dimension, class Real = double>
using SymmetricTensorField =
    TensorField<Real, SymmetricTensorLayout<Rank, Dimension>::component_count>;

/** @brief Non-owning strided view of a field of packed symmetric tensors. */
template <std::size_t Rank, std::size_t Dimension, class Real = double>
using SymmetricTensorFieldView =
    TensorFieldView<Real, SymmetricTensorLayout<Rank, Dimension>::component_count>;
}  // namespace libewald
