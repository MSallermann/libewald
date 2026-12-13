#pragma once
/** @file detail/mesh/prepared_operator.hpp
 * @brief Optional separable operators for prepared reciprocal mesh evaluation.
 */
#include <libewald/ewald/summation/reciprocal_space.hpp>

namespace libewald::detail
{
// An inherited opt-in must not bypass a derived kernel's reciprocal law.
template <class Kernel>
concept PreparedReciprocalKernel =
    requires { requires std::same_as<Kernel, typename Kernel::reciprocal_preparation_kernel>; };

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
        Real pr{}, pi{};
        for (std::size_t s = 0; s < Source::size; ++s)
        {
            pr += source.data()[s] * sr.data()[s];
            pi += source.data()[s] * si.data()[s];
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

template <class Kernel, bool = PreparedReciprocalKernel<Kernel>>
struct ReciprocalPreparation
{
    using type = typename Kernel::reciprocal_space_operator_type;
    static auto prepare(const Kernel& kernel, const typename Kernel::coordinate_type& k)
    {
        type result;
        kernel.reciprocal_space(k, kernel_output(result));
        return result;
    }
    template <class Source>
    LIBEWALD_HOST_DEVICE static auto apply(const Kernel& kernel,
                                           const type&   op,
                                           const Source& sr,
                                           const Source& si)
    {
        return apply_reciprocal_operator(kernel, op, sr, si);
    }
};
template <class Kernel>
struct ReciprocalPreparation<Kernel, true>
{
    using type = decltype(std::declval<Kernel>().prepare_reciprocal_space(
        std::declval<typename Kernel::coordinate_type>()));
    static auto prepare(const Kernel& kernel, const typename Kernel::coordinate_type& k)
    {
        return kernel.prepare_reciprocal_space(k);
    }
    template <class Source>
    LIBEWALD_HOST_DEVICE static auto apply(const Kernel&,
                                           const type&   op,
                                           const Source& sr,
                                           const Source& si)
    {
        return op.apply(sr, si);
    }
};
}  // namespace libewald::detail
