#pragma once

/** @file kernels/simd/coulomb_potential.hpp
 * @brief Opt-in host SIMD Coulomb kernel using Highway.
 * Requires Highway. No dependency
 * on this header is introduced by the ordinary kernels or evaluators.
 */
#include <libewald/core/real_space_tile.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/simd/erfc.hpp>
#include <libewald/kernels/simd/reciprocal.hpp>
#include <stdexcept>

namespace libewald::kernels
{
/** Coulomb kernel with SIMD across independent real-space particle pairs.
 * Prepared reciprocal maps also support SIMD across modes.
 * Self, zero-mode, and scalar real-space evaluation are inherited unchanged.
 * Vector width follows the compilation target; no runtime CPU dispatch is used.
 * Scalar remainder evaluation never reads beyond the active pair count.
 */
template <std::floating_point Real = double>
class SimdCoulombPotentialKernel : public CoulombPotentialKernel<Real>
{
    using Base = CoulombPotentialKernel<Real>;
    using Tag  = hwy::HWY_NAMESPACE::ScalableTag<Real>;
    std::size_t tile_size_;

   public:
    explicit SimdCoulombPotentialKernel(Real alpha, std::size_t tile_size = 32)
        : Base(alpha), tile_size_(tile_size)
    {
        if (tile_size == 0) throw std::invalid_argument("Real-space tile size must be positive");
    }
    [[nodiscard]] std::size_t preferred_real_space_tile_size() const noexcept { return tile_size_; }
    [[nodiscard]] static std::size_t vector_width() noexcept
    {
        return hwy::HWY_NAMESPACE::Lanes(Tag{});
    }

    [[nodiscard]] auto prepare_reciprocal_space(const typename Base::coordinate_type& k) const
    {
        const auto                 scalar = Base::prepare_reciprocal_space(k);
        typename Base::source_type source;
        source() = Real(1);
        return libewald::kernels::simd::SeparableReciprocalOperator<typename Base::source_type,
                                                                    typename Base::result_type>(
            {source, {scalar.real, scalar.imaginary}});
    }

    void evaluate_real_space_tile(const RealSpaceTile<typename Base::coordinate_type,
                                                      typename Base::source_type,
                                                      typename Base::result_type>& tile) const
    {
        const auto displacements = tile.displacements;
        const auto sources       = tile.sources;
        const auto results       = tile.results;
        assert(displacements.size() == sources.size() && sources.size() == results.size());
        const auto x   = displacements.component(0);
        const auto y   = displacements.component(1);
        const auto z   = displacements.component(2);
        const auto q   = sources.component();
        const auto out = results.component();
        namespace hn   = hwy::HWY_NAMESPACE;
        const Tag   d;
        const auto  width = hn::Lanes(d);
        std::size_t pair  = 0;
        for (; out.size() - pair >= width; pair += width)
        {
            const auto vx     = hn::LoadU(d, x.data() + pair);
            const auto vy     = hn::LoadU(d, y.data() + pair);
            const auto vz     = hn::LoadU(d, z.data() + pair);
            const auto charge = hn::LoadU(d, q.data() + pair);
            const auto radius =
                hn::Sqrt(hn::Add(hn::Add(hn::Mul(vx, vx), hn::Mul(vy, vy)), hn::Mul(vz, vz)));
            const auto screened = libewald::kernels::simd::erfc_nonnegative(
                d, hn::Mul(hn::Set(d, this->alpha()), radius));
            hn::StoreU(hn::Mul(charge, hn::Div(screened, radius)), d, out.data() + pair);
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
static_assert(RealSpaceTileKernel<SimdCoulombPotentialKernel<double>>);
static_assert(RealSpaceTileKernel<SimdCoulombPotentialKernel<float>>);
}  // namespace libewald::kernels
// Preserve the established application-facing names.
namespace libewald
{
using kernels::SimdCoulombPotentialKernel;
}  // namespace libewald
