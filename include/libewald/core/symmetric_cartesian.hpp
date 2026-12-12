#pragma once

/** @file core/symmetric_cartesian.hpp
 * @brief Packed symmetric Cartesian tensors, without a tracelessness constraint.
 */

#include <libewald/core/tensor.hpp>

namespace libewald
{
/** @brief Lexicographic unordered Cartesian components (xx, xy, xz, yy, yz, zz).
 * Values are ordinary tensor components, without permutation multiplicities.
 * Tensor rank is distinct from the single storage axis of the packed value.
 */
template <std::size_t Rank>
struct SymmetricCartesianLayout
{
    static constexpr std::size_t tensor_rank     = Rank;
    static constexpr std::size_t component_count = (Rank + 1) * (Rank + 2) / 2;

    /// @brief Packed index from counts of Cartesian indices.
    LIBEWALD_HOST_DEVICE static constexpr std::size_t component_for(std::size_t x,
                                                                    std::size_t y,
                                                                    std::size_t z) noexcept
    {
        assert(x + y + z == Rank);
        const auto remainder = y + z;
        return remainder * (remainder + 1) / 2 + z;
    }

    /// @brief Packed index for a row-major full Cartesian component.
    LIBEWALD_HOST_DEVICE static constexpr std::size_t from_cartesian(std::size_t linear) noexcept
    {
        std::array<std::size_t, 3> counts{};
        for (std::size_t i = 0; i < Rank; ++i)
        {
            ++counts[linear % 3];
            linear /= 3;
        }
        assert(linear == 0);
        return component_for(counts[0], counts[1], counts[2]);
    }
};

/** @brief One unweighted value per symmetric Cartesian component.
 * Use SymmetricCartesianLayout<Rank> to access full Cartesian indices.
 * The storage shape is one packed axis, including for rank zero.
 */
template <std::size_t Rank, class Real = double>
using SymmetricCartesianTensor = Tensor<Real, SymmetricCartesianLayout<Rank>::component_count>;
}  // namespace libewald
