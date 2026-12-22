#pragma once

/** @file ewald/multipole_reciprocal_strain.hpp
 * @brief Rank-factored Coulomb PME strain for packed symmetric multipoles.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <libewald/ewald/reciprocal_strain.hpp>
#include <libewald/kernels/multipole_reciprocal.hpp>
#include <numbers>
#include <utility>
#include <vector>

namespace libewald
{
/** @brief Combine multipole amplitudes before the global reciprocal strain reduction.
 *
 * For ranks Ranks..., form A(k) = sum_r w_r (-i)^r M_r(k):k^r and its three
 * k-derivatives. The returned tensor is D_ab sum_k c(k) G(k) |A(k)|^2 / V,
 * with G(k) = 4 pi exp(-k^2/(4 alpha^2))/k^2. It equals the sum of all ordered
 * source/target contractions with physical-potential symmetric multipole kernels.
 * Packed permutation multiplicities are included on both sides automatically.
 * The caller supplies rank normalization weights, the energy factor 1/2, and
 * its virial sign/transpose convention. Moments are fixed Cartesian tensors;
 * fractional particle coordinates, interpolation and the active-mode set are fixed.
 *
 * With mesh-weight differentiation, source spectra already contain scalar rho_r.
 * evaluate_core_into() sums w_r rho_r and differentiates only G(k)/V. The caller
 * must also contract the assignment-map strain with reciprocal particle fields;
 * evaluate_into() rejects this mode rather than returning an incomplete response.
 *
 * Spectra must share the prepared cell, grid, transform and assignment policy.
 * Native real storage includes conjugate multiplicities. Evaluation reads each
 * rank only once per active mode, performs no FFT, allocation or synchronization,
 * and leaves all source spectra intact. Separate workspaces allow concurrent use.
 */
template <SumExecutionPolicy Executor, MeshInterpolation Interpolation, std::size_t... Ranks>
class PreparedMultipoleReciprocalStrain
{
    static_assert(sizeof...(Ranks) > 0);
    using Real   = typename Interpolation::scalar_type;
    using Memory = libewald::execution::Memory<Executor>;
    static constexpr std::size_t                         rank_count = sizeof...(Ranks);
    static constexpr std::array<std::size_t, rank_count> ranks{Ranks...};
    static constexpr std::size_t components = (((Ranks + 1) * (Ranks + 2) / 2) + ...);
    template <std::size_t Index>
    LIBEWALD_HOST_DEVICE static constexpr std::size_t offset()
    {
        std::size_t result = 0;
        for (std::size_t i = 0; i < Index; ++i) result += (ranks[i] + 1) * (ranks[i] + 2) / 2;
        return result;
    }
    struct Mode
    {
        Tensor<Real, 3> k;
        Real            scale, radial_log_derivative;
    };
    PeriodicCell<Real>                                                cell_;
    ParticleMeshParameters<Real>                                      parameters_;
    Real                                                              alpha_;
    Interpolation                                                     interpolation_;
    std::shared_ptr<const libewald::mesh::MeshWindow<Real, Executor>> window_;
    typename Memory::template Buffer<Mode>                            modes_;
    typename Memory::template Buffer<std::size_t>                     points_;
    typename Memory::template Buffer<Real>                            factors_;
    std::shared_ptr<const int> identity_ = std::make_shared<const int>(0);

   public:
    using result_type  = Tensor<Real, 3, 3>;
    using spectra_type = std::array<MeshSpectrum<Real>, rank_count>;
    using weights_type = std::array<Real, rank_count>;

    /// Executor task, public for CUDA kernel launch instantiation.
    struct Reduction
    {
        using value_type                        = result_type;
        static constexpr std::size_t block_size = 64;
        const Mode*                  modes;
        const std::size_t*           points;
        const Real*                  factors;
        std::size_t                  count, grid_points;
        spectra_type                 spectra;
        weights_type                 weights;
        MeshDifferentiation          differentiation;
        result_type*                 partial;

        template <std::size_t Index>
        LIBEWALD_HOST_DEVICE void project(std::size_t mode, Real* ar, Real* ai) const
        {
            if (differentiation == MeshDifferentiation::mesh_weights)
            {
                // Assignment already contains source phases and permutations.
                // Its cell derivative belongs to the separate particle contraction.
                ar[0] += weights[Index] * spectra[Index].coefficients.real(points[mode]);
                ai[0] += weights[Index] * spectra[Index].coefficients.imaginary(points[mode]);
                return;
            }
            constexpr auto rank  = ranks[Index];
            constexpr auto size  = (rank + 1) * (rank + 2) / 2;
            constexpr auto first = offset<Index>();
            Real           pr[4]{}, pi[4]{};
            for (std::size_t c = 0; c < size; ++c)
            {
                const auto point = c * grid_points + points[mode];
                const Real sr    = spectra[Index].coefficients.real(point);
                const Real si    = spectra[Index].coefficients.imaginary(point);
                for (std::size_t d = 0; d < 4; ++d)
                {
                    const Real f = factors[(4 * (first + c) + d) * count + mode];
                    pr[d] += f * sr;
                    pi[d] += f * si;
                }
            }
            for (std::size_t d = 0; d < 4; ++d)
            {
                // Physical-potential source phase (-i)^rank, also for its gradient.
                if constexpr (rank % 4 == 0)
                {
                    ar[d] += weights[Index] * pr[d];
                    ai[d] += weights[Index] * pi[d];
                }
                if constexpr (rank % 4 == 1)
                {
                    ar[d] += weights[Index] * pi[d];
                    ai[d] -= weights[Index] * pr[d];
                }
                if constexpr (rank % 4 == 2)
                {
                    ar[d] -= weights[Index] * pr[d];
                    ai[d] -= weights[Index] * pi[d];
                }
                if constexpr (rank % 4 == 3)
                {
                    ar[d] -= weights[Index] * pi[d];
                    ai[d] += weights[Index] * pr[d];
                }
            }
        }
        template <std::size_t... I>
        LIBEWALD_HOST_DEVICE void project_all(std::size_t mode,
                                              Real*       ar,
                                              Real*       ai,
                                              std::index_sequence<I...>) const
        {
            (project<I>(mode, ar, ai), ...);
        }
        LIBEWALD_HOST_DEVICE void accumulate(std::size_t row,
                                             std::size_t term,
                                             value_type& value) const
        {
            const auto index = row * block_size + term;
            if (index >= count) return;
            Real ar[4]{}, ai[4]{};
            project_all(index, ar, ai, std::make_index_sequence<rank_count>{});
            const auto& mode = modes[index];
            const Real  norm = ar[0] * ar[0] + ai[0] * ai[0];
            for (std::size_t b = 0; b < 3; ++b)
            {
                const Real gradient = Real{2} * (ar[0] * ar[1 + b] + ai[0] * ai[1 + b]);
                for (std::size_t a = 0; a < 3; ++a)
                    value(a, b) -=
                        mode.scale *
                        ((a == b ? norm : Real{0}) +
                         mode.k(a) * (mode.radial_log_derivative * mode.k(b) * norm + gradient));
            }
        }
        LIBEWALD_HOST_DEVICE void store(std::size_t row, const value_type& value) const
        {
            partial[row] = value;
        }
    };

    /// Partial sums bound to one cell-specific preparation.
    class Workspace
    {
        friend class PreparedMultipoleReciprocalStrain;
        std::shared_ptr<const int>                    identity;
        typename Memory::template Buffer<result_type> partial;
        Workspace(std::shared_ptr<const int> id, std::size_t blocks, const Executor& e)
            : identity(std::move(id)), partial(Memory::template allocate<result_type>(blocks, e))
        {
        }

       public:
        Workspace(Workspace&&)            = default;
        Workspace& operator=(Workspace&&) = default;
    };

    /** @brief Prepare shared Coulomb factors and packed monomials for the requested ranks.
     * alpha is positive; parameters/interpolation must match the source PME plans.
     */
    PreparedMultipoleReciprocalStrain(PeriodicCell<Real>           cell,
                                      ParticleMeshParameters<Real> parameters,
                                      Real                         alpha,
                                      Interpolation                interpolation,
                                      const Executor&              e,
                                      FftTransform transform = FftTransform::complex)
        : PreparedMultipoleReciprocalStrain(
              cell, parameters, alpha, std::move(interpolation), e, transform, {})
    {
    }

    /// Refresh the cell while retaining interpolation corrections; recreate workspaces afterwards.
    void update_cell(PeriodicCell<Real> cell, const Executor& e)
    {
        Memory::validate(modes_, e);
        e.synchronize();
        *this = PreparedMultipoleReciprocalStrain(
            cell, parameters_, alpha_, interpolation_, e, window_->transform, window_);
    }

    /// Allocate executor-resident reduction scratch, reusable across evaluations.
    Workspace make_workspace(const Executor& e) const
    {
        Memory::validate(modes_, e);
        return Workspace(
            identity_, (modes_.size() + Reduction::block_size - 1) / Reduction::block_size, e);
    }

    /// Overwrite output with the raw strain tensor; spectra and weights follow template rank order.
    void evaluate_into(const spectra_type& spectra,
                       const weights_type& weights,
                       result_type*        output,
                       Workspace&          work,
                       const Executor&     e) const
    {
        if (parameters_.differentiation != MeshDifferentiation::spectral)
            throw std::invalid_argument(
                "Mesh-weight strain requires evaluate_core_into and assignment-map strain");
        evaluate_impl(spectra, weights, output, work, e);
    }

    /** @brief Overwrite output with the scalar-core response for mesh-weight spectra.
     * Returns sum_k c(k)/V |sum_r w_r rho_r(k)|^2 [-delta_ab G - k_a dG/dk_b],
     * including real-FFT conjugate multiplicities. No source phase or packed
     * multiplicity is applied again. The energy factor 1/2, virial convention,
     * and assignment-map response belong to the caller.
     */
    void evaluate_core_into(const spectra_type& spectra,
                            const weights_type& weights,
                            result_type*        output,
                            Workspace&          work,
                            const Executor&     e) const
    {
        if (parameters_.differentiation != MeshDifferentiation::mesh_weights)
            throw std::invalid_argument("Scalar-core strain requires mesh-weight spectra");
        evaluate_impl(spectra, weights, output, work, e);
    }

   private:
    void evaluate_impl(const spectra_type& spectra,
                       const weights_type& weights,
                       result_type*        output,
                       Workspace&          work,
                       const Executor&     e) const
    {
        const auto grid   = parameters_.grid;
        const auto points = spectral_grid(grid, window_->transform).point_count();
        for (std::size_t i = 0; i < rank_count; ++i)
        {
            const auto& s    = spectra[i];
            const auto  size = parameters_.differentiation == MeshDifferentiation::mesh_weights
                                   ? 1
                                   : (ranks[i] + 1) * (ranks[i] + 2) / 2;
            if (s.grid.x != grid.x || s.grid.y != grid.y || s.grid.z != grid.z ||
                s.transform != window_->transform || s.components != size ||
                s.differentiation != parameters_.differentiation ||
                s.coefficients.size() != size * points ||
                !std::equal(
                    cell_.lattice().data(), cell_.lattice().data() + 9, s.cell.lattice().data()))
                throw std::invalid_argument("Multipole reciprocal strain spectrum mismatch");
        }
        if (work.identity != identity_)
            throw std::invalid_argument("Multipole reciprocal strain workspace mismatch");
        Memory::validate(modes_, e);
        Memory::validate(points_, e);
        Memory::validate(factors_, e);
        Memory::validate(work.partial, e);
        e.reduce_sum(work.partial.size(),
                     Reduction::block_size,
                     Reduction{modes_.data(),
                               points_.data(),
                               factors_.data(),
                               modes_.size(),
                               points,
                               spectra,
                               weights,
                               parameters_.differentiation,
                               work.partial.data()});
        e.reduce_sum(1,
                     work.partial.size(),
                     libewald::detail::SumStrainBlocks<Real>{work.partial.data(), output});
    }

    template <std::size_t Index>
    static void prepare_rank(std::vector<Real>& factors, const std::vector<Mode>& modes)
    {
        constexpr auto rank = ranks[Index];
        constexpr auto size = (rank + 1) * (rank + 2) / 2;
        for (std::size_t i = 0; i < modes.size(); ++i)
            for (std::size_t c = 0; c < size; ++c)
            {
                // Products with omitted factors remain valid on all k-axis planes.
                const auto monomial = multipole::detail::reciprocal_monomial<rank>(modes[i].k, c);
                const auto multiplicity = multipole::detail::symmetric_multiplicity<rank>(c);
                for (std::size_t d = 0; d < 4; ++d)
                    factors[(4 * (offset<Index>() + c) + d) * modes.size() + i] =
                        static_cast<Real>(multiplicity) * monomial[d];
            }
    }
    PreparedMultipoleReciprocalStrain(
        PeriodicCell<Real>                                                cell,
        ParticleMeshParameters<Real>                                      parameters,
        Real                                                              alpha,
        Interpolation                                                     interpolation,
        const Executor&                                                   e,
        FftTransform                                                      transform,
        std::shared_ptr<const libewald::mesh::MeshWindow<Real, Executor>> window)
        : cell_(cell),
          parameters_(parameters),
          alpha_(alpha),
          interpolation_(std::move(interpolation)),
          window_(std::move(window))
    {
        if (!(alpha > Real{0}) || !std::isfinite(alpha))
            throw std::invalid_argument(
                "Multipole reciprocal strain requires positive finite alpha");
        if (!window_)
            window_ = std::make_shared<const libewald::mesh::MeshWindow<Real, Executor>>(
                parameters.grid, interpolation_, e, transform);
        std::vector<Mode>        modes;
        std::vector<std::size_t> points;
        const auto               corrections =
            libewald::mesh::prepare_mesh_modes(cell,
                                               parameters.grid,
                                               parameters.cutoffs.reciprocal_space,
                                               *window_,
                                               e,
                                               [&](std::size_t point, const auto& k)
                                               {
                                                   points.push_back(point);
                                                   modes.push_back({k, {}, {}});
                                               });
        for (std::size_t i = 0; i < modes.size(); ++i)
        {
            auto&      m  = modes[i];
            const Real k2 = libewald::detail::squared_norm(m.k);
            m.scale = corrections[points[i]] / cell.volume() * Real{4} * std::numbers::pi_v<Real> *
                      std::exp(-k2 / (Real{4} * alpha * alpha)) / k2;
            m.radial_log_derivative = -Real{1} / (Real{2} * alpha * alpha) - Real{2} / k2;
            const auto z            = points[i] % (parameters.grid.z / 2 + 1);
            if (transform == FftTransform::real && z != 0 &&
                !(parameters.grid.z % 2 == 0 && z == parameters.grid.z / 2))
                m.scale *= Real{2};
        }
        std::vector<Real> factors;
        if (parameters_.differentiation == MeshDifferentiation::spectral)
        {
            factors.resize(4 * components * modes.size());
            [&]<std::size_t... I>(std::index_sequence<I...>)
            { (prepare_rank<I>(factors, modes), ...); }(std::make_index_sequence<rank_count>{});
        }
        modes_   = Memory::upload(modes, e);
        points_  = Memory::upload(points, e);
        factors_ = Memory::upload(factors, e);
    }
};
}  // namespace libewald
