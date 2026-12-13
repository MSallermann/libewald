#pragma once

/** @file ewald/reciprocal_strain.hpp
 * @brief Global PME strain contractions without inverse FFTs or interpolation.
 */
#include <libewald/detail/mesh/prepared_operator.hpp>
#include <libewald/ewald/evaluation/config.hpp>
#include <libewald/ewald/mesh/parameters.hpp>
#include <libewald/ewald/mesh/spectrum.hpp>
#include <libewald/ewald/strain.hpp>
#include <libewald/ewald/summation/reciprocal_space.hpp>
#include <libewald/execution/memory.hpp>
#include <memory>

namespace libewald
{
namespace detail
{
template <class Kernel>
concept PreparedReciprocalStrainKernel =
    PreparedReciprocalKernel<Kernel> &&
    requires(const Kernel& kernel, const typename Kernel::coordinate_type& k) {
        kernel.prepare_reciprocal_strain(k);
    };
template <class Kernel, bool = PreparedReciprocalStrainKernel<Kernel>>
struct ReciprocalStrainPreparation
{
    using type = typename StrainDerivativeKernel<Kernel>::reciprocal_space_operator_type;
    static auto prepare(const StrainDerivativeKernel<Kernel>&   derivative,
                        const typename Kernel::coordinate_type& k)
    {
        type result;
        derivative.reciprocal_space(k, kernel_output(result));
        return result;
    }
};
template <class Kernel>
struct ReciprocalStrainPreparation<Kernel, true>
{
    using type = decltype(std::declval<Kernel>().prepare_reciprocal_strain(
        std::declval<typename Kernel::coordinate_type>()));
    static auto prepare(const StrainDerivativeKernel<Kernel>&   derivative,
                        const typename Kernel::coordinate_type& k)
    {
        return derivative.kernel().prepare_reciprocal_strain(k);
    }
};

template <class Kernel, class Executor>
struct ReciprocalStrainReduction
{
    using Real       = kernel_scalar_t<Kernel>;
    using Derivative = StrainDerivativeKernel<Kernel>;
    using value_type = Tensor<Real, 3, 3>;
    typename ExecutionMemory<Executor>::template Capture<Derivative>                   derivative;
    typename ExecutionMemory<Executor>::template Capture<typename Kernel::result_type> weights;
    const typename ReciprocalStrainPreparation<Kernel>::type*                          operators;
    const std::size_t*                                                                 points;
    const Real*                                                                        scales;
    std::size_t                  count, grid_points;
    ComplexView<const Real>      source, target;
    value_type*                  partial;
    static constexpr std::size_t block_size = 64;

    LIBEWALD_HOST_DEVICE void accumulate(std::size_t row, std::size_t term, value_type& value) const
    {
        const auto mode = row * block_size + term;
        if (mode >= count) return;
        const auto                   point = points[mode];
        typename Kernel::source_type real{}, imaginary{};
        for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
        {
            real.data()[c]      = source.real(c * grid_points + point);
            imaginary.data()[c] = source.imaginary(c * grid_points + point);
        }
        if constexpr (PreparedReciprocalStrainKernel<Kernel> || requires {
                          requires std::same_as<Kernel,
                                                typename Kernel::reciprocal_bilinear_kernel>;
                      })
        {
            typename Kernel::result_type tr{}, ti{};
            for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
            {
                tr.data()[c] =
                    scales[mode] * weights.data()[c] * target.real(c * grid_points + point);
                ti.data()[c] =
                    scales[mode] * weights.data()[c] * target.imaginary(c * grid_points + point);
            }
            const auto response = [&]
            {
                if constexpr (PreparedReciprocalStrainKernel<Kernel>)
                    return operators[mode].contract(real, imaginary, tr, ti);
                else
                    return derivative.kernel().contract_reciprocal_strain_bilinear(
                        operators[mode], real, imaginary, tr, ti);
            }();
            for (std::size_t ab = 0; ab < 9; ++ab) value.data()[ab] += response.data()[ab];
            return;
        }
        else
        {
            // Split-complex application retains imaginary odd-rank interactions.
            // This temporary is per mode, never a strain-result mesh.
            const auto response =
                apply_reciprocal_operator(derivative, operators[mode], real, imaginary);
            for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
            {
                const auto tr = target.real(c * grid_points + point);
                const auto ti = target.imaginary(c * grid_points + point);
                for (std::size_t ab = 0; ab < 9; ++ab)
                    value.data()[ab] += scales[mode] * weights.data()[c] *
                                        (tr * response.real.data()[9 * c + ab] +
                                         ti * response.imaginary.data()[9 * c + ab]);
            }
        }
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t row, const value_type& value) const
    {
        partial[row] = value;
    }
};
template <class Real>
struct SumStrainBlocks
{
    using value_type = Tensor<Real, 3, 3>;
    const value_type*         partial;
    value_type*               output;
    LIBEWALD_HOST_DEVICE void accumulate(std::size_t, std::size_t term, value_type& value) const
    {
        for (std::size_t ab = 0; ab < 9; ++ab) value.data()[ab] += partial[term].data()[ab];
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t, const value_type& value) const { *output = value; }
};
}  // namespace detail

/** @brief Prepared bilinear contraction of the discrete PME strain response.
 * Computes R_ab = Re sum_k c_k/V T_hat^* D_ab K S_hat, with optional
 * component weights on T. D_ab K includes volume differentiation, as specified
 * by StrainKernel. Both spectra use unnormalized forward FFTs of the same
 * assignment/interpolation policy. There is no mesh-size divisor and no extra
 * factor for conjugate modes: all active modes of the full complex grid occur once.
 *
 * This is the derivative at fixed fractional positions, Cartesian sources and
 * targets, mesh dimensions, kernel parameters, and active-mode set. The window
 * correction is then constant. Moment deformation and energy/sign conventions
 * belong to the caller. In particular this class applies no half factor or
 * strain-index transpose. The local strain-field API is unaffected.
 *
 * Prepare once per cell/kernel/mesh, and allocate a workspace per concurrent use.
 * The executor owns scratch placement; evaluate_into queues no inverse FFT,
 * particle gather, allocation, or host synchronization.
 */
template <StrainKernel       Kernel,
          SumExecutionPolicy Executor,
          MeshInterpolation  Interpolation =
              BSplineMeshInterpolation<8, detail::kernel_scalar_t<Kernel>>>
class PreparedReciprocalStrain
{
    using Real       = detail::kernel_scalar_t<Kernel>;
    using Memory     = detail::ExecutionMemory<Executor>;
    using Derivative = StrainDerivativeKernel<Kernel>;
    using Operator   = typename detail::ReciprocalStrainPreparation<Kernel>::type;
    using Task       = detail::ReciprocalStrainReduction<Kernel, Executor>;
    PeriodicCell<Real>                            cell_;
    GridShape                                     grid_;
    Derivative                                    derivative_;
    typename Kernel::result_type                  weights_;
    typename Memory::template Buffer<Operator>    operators_;
    typename Memory::template Buffer<std::size_t> points_;
    typename Memory::template Buffer<Real>        scales_;
    // Shared identity also survives moves of the prepared object.
    std::shared_ptr<const int> identity_ = std::make_shared<const int>(0);

    void validate_spectrum(const MeshSpectrum<Real>& spectrum, std::size_t components) const
    {
        if (spectrum.components != components || spectrum.grid.x != grid_.x ||
            spectrum.grid.y != grid_.y || spectrum.grid.z != grid_.z ||
            spectrum.coefficients.size() != components * grid_.point_count())
            throw std::invalid_argument("Reciprocal strain spectrum layout mismatch");
        for (std::size_t c = 0; c < 9; ++c)
            if (spectrum.cell.lattice().data()[c] != cell_.lattice().data()[c])
                throw std::invalid_argument("Reciprocal strain spectrum cell mismatch");
    }

   public:
    using result_type = Tensor<Real, 3, 3>;
    /** @brief Independent executor-resident reduction scratch. */
    struct Workspace
    {
       private:
        friend class PreparedReciprocalStrain;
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

    /** @brief Prepare active operators and target-component contraction weights.
     * Packed source multiplicities remain in Kernel; put target multiplicities
     * in weights exactly once. Uniform rank prefactors may also be included.
     */
    PreparedReciprocalStrain(PeriodicCell<Real>           cell,
                             ParticleMeshParameters<Real> parameters,
                             Kernel                       kernel,
                             typename Kernel::result_type weights,
                             Interpolation                interpolation,
                             const Executor&              e)
        : cell_(cell), grid_(parameters.grid), derivative_(std::move(kernel)), weights_(weights)
    {
        std::vector<Operator>    operators;
        std::vector<std::size_t> points;
        const auto               corrections = detail::prepare_mesh_modes(
            cell_,
            grid_,
            parameters.reciprocal_space_cutoff,
            interpolation,
            [&](std::size_t point, const auto& k)
            {
                points.push_back(point);
                operators.push_back(
                    detail::ReciprocalStrainPreparation<Kernel>::prepare(derivative_, k));
            });
        std::vector<Real> scales;
        scales.reserve(points.size());
        for (const auto point : points) scales.push_back(corrections[point] / cell_.volume());
        operators_ = Memory::upload(std::move(operators), e);
        points_    = Memory::upload(std::move(points), e);
        scales_    = Memory::upload(std::move(scales), e);
    }

    /// @brief Allocate block sums outside the evaluation loop.
    Workspace make_workspace(const Executor& e) const
    {
        return Workspace(identity_, (points_.size() + Task::block_size - 1) / Task::block_size, e);
    }

    /** @brief Overwrite one nine-component tensor in executor-accessible memory.
     * Spectra, scratch, and output must outlive queued work. Inputs must use this
     * preparation's interpolation policy; spectra may be borrowed from distinct
     * plans when their assignment policies, cells and grids agree.
     */
    void evaluate_into(const MeshSpectrum<Real>& source,
                       const MeshSpectrum<Real>& target,
                       result_type*              output,
                       Workspace&                work,
                       const Executor&           e) const
    {
        validate_spectrum(source, Kernel::source_type::size);
        validate_spectrum(target, Kernel::result_type::size);
        if (work.identity != identity_)
            throw std::invalid_argument(
                "Reciprocal strain workspace belongs to another preparation");
        Memory::validate(operators_, e);
        Memory::validate(points_, e);
        Memory::validate(scales_, e);
        Memory::validate(work.partial, e);
        e.reduce_sum(work.partial.size(),
                     Task::block_size,
                     Task{derivative_,
                          weights_,
                          operators_.data(),
                          points_.data(),
                          scales_.data(),
                          points_.size(),
                          grid_.point_count(),
                          source.coefficients,
                          target.coefficients,
                          work.partial.data()});
        e.reduce_sum(
            1, work.partial.size(), detail::SumStrainBlocks<Real>{work.partial.data(), output});
    }
};
}  // namespace libewald
