#pragma once
/** @file kernels/multipole_reciprocal.hpp
 * @brief Separable Fourier multipole operators and their global strain contractions.
 */
#include <libewald/detail/mesh/prepared_operator.hpp>
#include <libewald/kernels/multipole_conversion.hpp>

namespace libewald::multipole::detail
{
/** @brief A canonical monomial and its three derivatives, including on k-axis planes. */
template <std::size_t Rank, class Real>
LIBEWALD_HOST_DEVICE auto reciprocal_monomial(const Tensor<Real, 3>& k, std::size_t component)
{
    std::array<Real, 4> result{Real{1}, Real{0}, Real{0}, Real{0}};
    const auto          indices = canonical_symmetric_indices<Rank>(component);
    for (auto axis : indices) result[0] *= k(axis);
    // Products with one omitted factor avoid division by k, which can be zero.
    for (std::size_t i = 0; i < Rank; ++i)
    {
        Real term{1};
        for (std::size_t j = 0; j < Rank; ++j)
            if (i != j) term *= k(indices[j]);
        result[1 + indices[i]] += term;
    }
    return result;
}

/** @brief Compact mode data for D_ab K = -delta_ab K - k_a partial_b K.
 * Gradients exclude the radial factor's derivative, which is added through
 * radial_log_derivative. The volume derivative contributes -delta_ab K.
 */
template <class Source, class Result>
struct SeparableReciprocalStrain
{
    using Real = typename Source::value_type;
    libewald::detail::SeparableReciprocalOperator<Source, Result> value;
    std::array<Source, 3>                                         source_gradient{};
    std::array<SplitComplexOperator<Result>, 3>                   field_gradient{};
    Tensor<Real, 3>                                               k;
    Real                                                          radial_log_derivative;

    [[nodiscard]] LIBEWALD_HOST_DEVICE Tensor<Real, 3, 3> contract(const Source& sr,
                                                                   const Source& si,
                                                                   const Result& tr,
                                                                   const Result& ti) const noexcept
    {
        Real            pr{}, pi{}, qr{}, qi{};
        Tensor<Real, 3> dpr{}, dpi{}, dqr{}, dqi{};
        for (std::size_t s = 0; s < Source::size; ++s)
        {
            pr += value.source.data()[s] * sr.data()[s];
            pi += value.source.data()[s] * si.data()[s];
            for (std::size_t b = 0; b < 3; ++b)
            {
                dpr(b) += source_gradient[b].data()[s] * sr.data()[s];
                dpi(b) += source_gradient[b].data()[s] * si.data()[s];
            }
        }
        // q = sum_c conj(T_c) field_c. Target multiplicities arrive in T.
        for (std::size_t c = 0; c < Result::size; ++c)
        {
            qr += tr.data()[c] * value.field.real.data()[c] +
                  ti.data()[c] * value.field.imaginary.data()[c];
            qi += tr.data()[c] * value.field.imaginary.data()[c] -
                  ti.data()[c] * value.field.real.data()[c];
            for (std::size_t b = 0; b < 3; ++b)
            {
                dqr(b) += tr.data()[c] * field_gradient[b].real.data()[c] +
                          ti.data()[c] * field_gradient[b].imaginary.data()[c];
                dqi(b) += tr.data()[c] * field_gradient[b].imaginary.data()[c] -
                          ti.data()[c] * field_gradient[b].real.data()[c];
            }
        }
        const Real         product = qr * pr - qi * pi;
        Tensor<Real, 3, 3> result{};
        for (std::size_t b = 0; b < 3; ++b)
        {
            const Real derivative = radial_log_derivative * k(b) * product + dqr(b) * pr -
                                    dqi(b) * pi + qr * dpr(b) - qi * dpi(b);
            for (std::size_t a = 0; a < 3; ++a)
                result(a, b) = -k(a) * derivative - (a == b ? product : Real{0});
        }
        return result;
    }
};

/** @brief Factor the existing packed Cartesian/tesseral operator, including phase.
 * This is the same discrete operator; no continuum or assignment approximation
 * is introduced. Tesseral conversion is applied only to the source factors.
 */
template <std::size_t               SourceRank,
          std::size_t               FieldRank,
          bool                      Tesseral,
          MultipoleKernelConvention Convention,
          class Real>
auto prepare_reciprocal_multipole(const Tensor<Real, 3>& k, Real alpha)
{
    using Source = std::conditional_t<Tesseral,
                                      TesseralSource<SourceRank, Real>,
                                      SymmetricSource<SourceRank, Real>>;
    using Result =
        std::conditional_t<FieldRank == 0, Tensor<Real>, SymmetricCartesianTensor<FieldRank, Real>>;
    SeparableReciprocalStrain<Source, Result> result{};
    result.k = k;
    Real k2{};
    for (std::size_t b = 0; b < 3; ++b) k2 += k(b) * k(b);
    assert(k2 > 0);
    constexpr auto phase   = (SourceRank + FieldRank) % 4;
    constexpr Real sign    = Convention == MultipoleKernelConvention::raw_derivative
                                 ? Real{1}
                                 : (SourceRank % 2 == 0 ? Real{1} : -Real{1});
    const Real coefficient = sign * (phase < 2 ? Real{1} : -Real{1}) * Real{4} *
                             std::numbers::pi_v<Real> * std::exp(-k2 / (Real{4} * alpha * alpha)) /
                             k2;
    result.radial_log_derivative = -Real{1} / (Real{2} * alpha * alpha) - Real{2} / k2;
    for (std::size_t c = 0; c < Result::size; ++c)
    {
        const auto monomial = reciprocal_monomial<FieldRank>(k, c);
        auto&      field = phase % 2 == 0 ? result.value.field.real : result.value.field.imaginary;
        field.data()[c]  = coefficient * monomial[0];
        for (std::size_t b = 0; b < 3; ++b)
        {
            auto& gradient =
                phase % 2 == 0 ? result.field_gradient[b].real : result.field_gradient[b].imaginary;
            gradient.data()[c] = coefficient * monomial[1 + b];
        }
    }
    for (std::size_t s = 0; s < SymmetricSource<SourceRank, Real>::size; ++s)
    {
        auto monomial = reciprocal_monomial<SourceRank>(k, s);
        for (auto& v : monomial) v *= static_cast<Real>(symmetric_multiplicity<SourceRank>(s));
        if constexpr (Tesseral)
        {
            constexpr auto basis = tesseral_basis_coefficients<SourceRank, Real>();
            for (std::size_t t = 0; t < Source::size; ++t)
            {
                const Real coefficient = basis[s * Source::size + t];
                result.value.source.data()[t] += coefficient * monomial[0];
                for (std::size_t b = 0; b < 3; ++b)
                    result.source_gradient[b].data()[t] += coefficient * monomial[1 + b];
            }
        }
        else
        {
            result.value.source.data()[s] = monomial[0];
            for (std::size_t b = 0; b < 3; ++b)
                result.source_gradient[b].data()[s] = monomial[1 + b];
        }
    }
    return result;
}
}  // namespace libewald::multipole::detail
