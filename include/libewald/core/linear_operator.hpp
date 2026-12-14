#pragma once

/** @file core/linear_operator.hpp
 * @brief Explicit real linear maps for prepared source-to-field operations.
 */
#include <libewald/core/tensor_contraction.hpp>

namespace libewald
{
/** A dense real map. Tensor axes are result axes followed by source axes.
 * Representation weights belong in coefficients, never in the evaluator.
 */
template <class Result, class Operator>
struct DenseOperator
{
    Operator coefficients{};

    template <class Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE Result apply(const Source& source) const noexcept
    {
        const auto value = contract(coefficients, source);
        static_assert(decltype(value)::size == Result::size);
        Result result;
        for (std::size_t c = 0; c < Result::size; ++c) result.data()[c] = value.data()[c];
        return result;
    }
};

/// The identically zero map, without dense storage or source reads.
template <class Result>
struct ZeroOperator
{
    template <class Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE Result apply(const Source&) const noexcept
    {
        return {};
    }
};
}  // namespace libewald
