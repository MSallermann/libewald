#pragma once
/** @file ewald/mesh/prepared_operator.hpp
 * @brief Prepared reciprocal maps and separable operators for prepared reciprocal mesh evaluation.
 */
#include <libewald/ewald/summation/reciprocal_space.hpp>

namespace libewald::mesh
{
/** @brief Real source projection followed by a complex field expansion.
 * Source permutation weights belong in source; field contains the phase,
 * radial coefficient and field monomials. Mesh/volume factors stay in the caller.
 */
template <class Source, class Result>
struct SeparableReciprocalOperator
{
    Source                       source{};
    SplitComplexOperator<Result> field{};

    template <class S>
    [[nodiscard]] LIBEWALD_HOST_DEVICE SplitComplexOperator<Result> apply(
        const S& sr, const S& si) const noexcept
    {
        using Real = typename Source::value_type;
        Real       pr{}, pi{};
        const auto ro = libewald::detail::logical_offsets<0, S::rank>(sr);
        const auto io = libewald::detail::logical_offsets<0, S::rank>(si);
        for (std::size_t s = 0; s < Source::size; ++s)
        {
            pr += source.data()[s] * sr.data()[ro[s]];
            pi += source.data()[s] * si.data()[io[s]];
        }
        SplitComplexOperator<Result> result{};
        for (std::size_t c = 0; c < Result::size; ++c)
        {
            result.real.data()[c]      = field.real.data()[c] * pr - field.imaginary.data()[c] * pi;
            result.imaginary.data()[c] = field.real.data()[c] * pi + field.imaginary.data()[c] * pr;
        }
        return result;
    }
};

}  // namespace libewald::mesh
