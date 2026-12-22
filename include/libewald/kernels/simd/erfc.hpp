#pragma once

#include <hwy/contrib/math/math-inl.h>
#include <hwy/highway.h>

#include <array>
#include <type_traits>

namespace libewald::kernels::simd
{
namespace hn = hwy::HWY_NAMESPACE;

// Coefficients are ordered from highest to lowest power.
template <class D, std::size_t N>
HWY_INLINE auto polynomial(D d, hn::Vec<D> x, const std::array<double, N>& coefficients)
{
    using Real = hn::TFromD<D>;
    auto value = hn::Set(d, Real(coefficients[0]));
    for (std::size_t i = 1; i < N; ++i)
        value = hn::MulAdd(value, x, hn::Set(d, Real(coefficients[i])));
    return value;
}

/** Complementary error function for nonnegative arguments, across particle pairs.
 * Cody's rational Chebyshev coefficients (Math. Comp. 23, 1969, pp. 631–638),
 * tabulated at https://netlib.org/specfun/erf. Evaluate erfc directly in the
 * tail, avoiding cancellation from 1 - erf(x). All arithmetic, including Exp,
 * uses Highway vectors. This is an approximation, not a correctly rounded libm.
 */
template <class D>
HWY_INLINE auto erfc_nonnegative(D d, hn::Vec<D> argument, hn::Vec<D> gaussian)
{
    using Real = hn::TFromD<D>;
    // Beyond these values erfc rounds to zero, including subnormal outputs.
    constexpr Real limit  = std::is_same_v<Real, float> ? Real(11) : Real(28);
    const auto     x      = hn::Min(argument, hn::Set(d, limit));
    const auto     small  = hn::Lt(x, hn::Set(d, Real(0.46875)));
    auto           result = hn::Zero(d);
    if (!hn::AllTrue(d, small))
    {
        constexpr std::array numerator{2.15311535474403846e-8,
                                       5.64188496988670089e-1,
                                       8.88314979438837594,
                                       6.61191906371416295e1,
                                       2.98635138197400131e2,
                                       8.81952221241769090e2,
                                       1.71204761263407058e3,
                                       2.05107837782607147e3,
                                       1.23033935479799725e3};
        constexpr std::array denominator{1.,
                                         1.57449261107098347e1,
                                         1.17693950891312499e2,
                                         5.37181101862009858e2,
                                         1.62138957456669019e3,
                                         3.29079923573345963e3,
                                         4.36261909014324716e3,
                                         3.43936767414372164e3,
                                         1.23033935480374942e3};
        result           = hn::Div(polynomial(d, x, numerator), polynomial(d, x, denominator));
        const auto large = hn::Gt(x, hn::Set(d, Real(4)));
        if (!hn::AllFalse(d, large))
        {
            constexpr std::array tail_numerator{1.63153871373020978e-2,
                                                3.05326634961232344e-1,
                                                3.60344899949804439e-1,
                                                1.25781726111229246e-1,
                                                1.60837851487422766e-2,
                                                6.58749161529837803e-4};
            constexpr std::array tail_denominator{1.,
                                                  2.56852019228982242,
                                                  1.87295284992346047,
                                                  5.27905102951428412e-1,
                                                  6.05183413124413191e-2,
                                                  2.33520497626869185e-3};
            const auto           tail_x = hn::Max(x, hn::Set(d, Real(4)));
            const auto inverse_squared  = hn::Div(hn::Set(d, Real(1)), hn::Mul(tail_x, tail_x));
            const auto correction =
                hn::Mul(inverse_squared,
                        hn::Div(polynomial(d, inverse_squared, tail_numerator),
                                polynomial(d, inverse_squared, tail_denominator)));
            const auto tail =
                hn::Div(hn::Sub(hn::Set(d, Real(0.56418958354775628695)), correction), tail_x);
            result = hn::IfThenElse(large, tail, result);
        }
        result = hn::Mul(result, gaussian);
    }
    if (!hn::AllFalse(d, small))
    {
        constexpr std::array numerator{1.85777706184603153e-1,
                                       3.16112374387056560,
                                       1.13864154151050156e2,
                                       3.77485237685302021e2,
                                       3.20937758913846947e3};
        constexpr std::array denominator{1.,
                                         2.36012909523441209e1,
                                         2.44024637934444173e2,
                                         1.28261652607737228e3,
                                         2.84423683343917062e3};
        const auto           squared = hn::Mul(x, x);
        const auto           erf     = hn::Mul(
            x, hn::Div(polynomial(d, squared, numerator), polynomial(d, squared, denominator)));
        result = hn::IfThenElse(small, hn::Sub(hn::Set(d, Real(1)), erf), result);
    }
    result = hn::IfThenElse(hn::Ge(argument, hn::Set(d, limit)), hn::Zero(d), result);
    return hn::IfThenElse(hn::IsNaN(argument), argument, result);
}
// The three-argument form shares exp(-x*x) with multipole radial derivatives.
template <class D>
HWY_INLINE auto erfc_nonnegative(D d, hn::Vec<D> argument)
{
    using Real           = hn::TFromD<D>;
    constexpr Real limit = std::is_same_v<Real, float> ? Real(11) : Real(28);
    const auto     x     = hn::Min(argument, hn::Set(d, limit));
    return erfc_nonnegative(d, argument, hn::Exp(d, hn::Neg(hn::Mul(x, x))));
}
}  // namespace libewald::kernels::simd
