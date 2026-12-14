#pragma once

/** @file core/reciprocal_operator.hpp
 * @brief Explicit dense Fourier-space linear maps.
 */
#include <libewald/core/kernel.hpp>
#include <libewald/core/linear_operator.hpp>

namespace libewald
{
/** @brief A dense complex map from source components to field components.
 * Operator axes are result axes followed by source axes. Both complex parts
 * are stored explicitly; separable kernels can provide smaller representations.
 */
template <class Result, class Operator>
struct DenseReciprocalOperator
{
    Operator real{};
    Operator imaginary{};

    template <class Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE SplitComplexOperator<Result> apply(
        const Source& sr, const Source& si) const noexcept
    {
        auto       rr = DenseOperator<Result, Operator>{real}.apply(sr);
        auto       ri = DenseOperator<Result, Operator>{real}.apply(si);
        const auto ii = DenseOperator<Result, Operator>{imaginary}.apply(si);
        const auto ir = DenseOperator<Result, Operator>{imaginary}.apply(sr);
        for (std::size_t c = 0; c < Result::size; ++c)
        {
            rr.data()[c] -= ii.data()[c];
            ri.data()[c] += ir.data()[c];
        }
        return {rr, ri};
    }
};
}  // namespace libewald
