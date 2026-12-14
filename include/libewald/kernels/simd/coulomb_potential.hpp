#pragma once

/** @file kernels/simd/coulomb_potential.hpp
 * @brief Opt-in host SIMD prototype using the C++ Parallelism TS.
 * Requires a standard library providing <experimental/simd>. No dependency
 * on this header is introduced by the ordinary kernels or evaluators.
 */
#include <experimental/simd>
#include <libewald/core/kernel_batch.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <stdexcept>

namespace libewald
{
/** Coulomb kernel with SIMD across independent real-space particle pairs.
 * Reciprocal, self, zero-mode, and scalar evaluation are inherited unchanged.
 * Vector width follows the compilation target; no runtime CPU dispatch is used.
 * Scalar remainder evaluation never reads beyond the active pair count.
 */
template <std::floating_point Real = double>
class SimdCoulombPotentialKernel : public CoulombPotentialKernel<Real>
{
    using Base   = CoulombPotentialKernel<Real>;
    using Vector = std::experimental::native_simd<Real>;
    std::size_t batch_size_;

   public:
    explicit SimdCoulombPotentialKernel(Real alpha, std::size_t batch_size = 32)
        : Base(alpha), batch_size_(batch_size)
    {
        if (batch_size == 0) throw std::invalid_argument("Real-space batch size must be positive");
    }
    [[nodiscard]] std::size_t preferred_real_space_batch_size() const noexcept
    {
        return batch_size_;
    }
    [[nodiscard]] static constexpr std::size_t vector_width() noexcept { return Vector::size(); }

    void evaluate_real_space_batch(TensorFieldView<const Real, 3> displacements,
                                   TensorFieldView<const Real>    sources,
                                   TensorFieldView<Real>          results) const
    {
        assert(displacements.size() == sources.size() && sources.size() == results.size());
        const auto     x         = displacements.component(0);
        const auto     y         = displacements.component(1);
        const auto     z         = displacements.component(2);
        const auto     q         = sources.component();
        const auto     out       = results.component();
        constexpr auto unaligned = std::experimental::element_aligned;
        std::size_t    pair      = 0;
        for (; out.size() - pair >= Vector::size(); pair += Vector::size())
        {
            const Vector vx(x.data() + pair, unaligned);
            const Vector vy(y.data() + pair, unaligned);
            const Vector vz(z.data() + pair, unaligned);
            const Vector charge(q.data() + pair, unaligned);
            const Vector radius = std::experimental::sqrt(vx * vx + vy * vy + vz * vz);
            const Vector value =
                charge * (std::experimental::erfc(Vector(this->alpha()) * radius) / radius);
            value.copy_to(out.data() + pair, unaligned);
        }
        for (; pair < out.size(); ++pair)
        {
            typename Base::coordinate_type r;
            r(0)      = x[pair];
            r(1)      = y[pair];
            r(2)      = z[pair];
            out[pair] = this->evaluate_real_space(r, sources[pair])();
        }
    }
};
static_assert(BatchedRealSpaceKernel<SimdCoulombPotentialKernel<double>>);
static_assert(BatchedRealSpaceKernel<SimdCoulombPotentialKernel<float>>);
}  // namespace libewald
