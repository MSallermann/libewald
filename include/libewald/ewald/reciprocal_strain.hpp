#pragma once

/** @file ewald/reciprocal_strain.hpp
 * @brief Global PME strain contractions without inverse FFTs or interpolation.
 */
#include <libewald/ewald/evaluation/config.hpp>
#include <libewald/ewald/mesh/parameters.hpp>
#include <libewald/ewald/mesh/prepare.hpp>
#include <libewald/ewald/mesh/prepared_operator.hpp>
#include <libewald/ewald/mesh/spectrum.hpp>
#include <libewald/ewald/reciprocal_strain_traits.hpp>
#include <libewald/ewald/strain.hpp>
#include <libewald/ewald/summation/reciprocal_space.hpp>
#include <libewald/execution/memory.hpp>
#include <memory>

namespace libewald
{
namespace detail
{
template <class Kernel>
concept PreparedReciprocalStrainKernel = requires {
    requires std::same_as<Kernel, typename Kernel::reciprocal_strain_preparation_kernel>;
} && requires(const Kernel& kernel, const typename Kernel::coordinate_type& k) {
    kernel.prepare_reciprocal_strain(k);
};

/**
 * Selects the implementation used to build the strain operator for one
 * reciprocal-space mode.
 *
 * Most kernels expose their reciprocal operator through
 * `StrainDerivativeKernel`.  Kernels with a more efficient separable or
 * bilinear representation can opt in by providing
 * `prepare_reciprocal_strain(k)`.  Keeping this choice here means that the
 * reduction below has one interface while still allowing a kernel to avoid
 * constructing a full nine-component field operator for every mode.
 */
template <class Kernel, bool = PreparedReciprocalStrainKernel<Kernel>>
struct ReciprocalStrainPreparation
{
    using type = prepared_reciprocal_operator_t<StrainDerivativeKernel<Kernel>>;

    /** Build the generic nine-component reciprocal strain operator at `k`. */
    LIBEWALD_HOST_DEVICE static auto prepare(const StrainDerivativeKernel<Kernel>&   derivative,
                                             const typename Kernel::coordinate_type& k)
    {
        return derivative.prepare_reciprocal_space(k);
    }
};
template <class Kernel>
struct ReciprocalStrainPreparation<Kernel, true>
{
    using type = decltype(std::declval<Kernel>().prepare_reciprocal_strain(
        std::declval<typename Kernel::coordinate_type>()));

    /** Ask the kernel for its specialized per-mode strain representation. */
    LIBEWALD_HOST_DEVICE static auto prepare(const StrainDerivativeKernel<Kernel>&   derivative,
                                             const typename Kernel::coordinate_type& k)
    {
        return derivative.kernel().prepare_reciprocal_strain(k);
    }
};

template <class Kernel, class Executor>
struct ReciprocalStrainReduction
{
    using Traits     = ReciprocalStrainTraits<Kernel>;
    using Real       = kernel_scalar_t<Kernel>;
    using Source     = typename Traits::source_type;
    using Target     = typename Traits::target_type;
    using Weights    = typename Traits::weights_type;
    using Derivative = StrainDerivativeKernel<Kernel>;
    using value_type = Tensor<Real, 3, 3>;
    typename libewald::execution::Memory<Executor>::template Capture<Derivative> derivative;
    typename libewald::execution::Memory<Executor>::template Capture<Weights>    weights;
    const typename ReciprocalStrainPreparation<Kernel>::type*                    operators;
    const std::size_t*                                                           points;
    const Real*                                                                  scales;
    std::size_t                                                                  count, grid_points;
    MeshSpectrum<Real>                                                           source, target;
    value_type*                                                                  partial;
    static constexpr std::size_t                                                 block_size = 64;

    /**
     * Accumulate the contribution of one Fourier mode into a block sum.
     *
     * The executor invokes this function for a rectangular set of
     * `(row, term)` indices.  A row corresponds to one reduction block and a
     * term selects one active Fourier mode in that block.  `source` and
     * `target` are the forward-transformed mesh channels; no inverse transform
     * or particle interpolation is involved.  `scales` contains the mesh
     * assignment correction divided by the cell volume.  The target channels
     * are multiplied by `weights` here so that target multiplicities enter
     * exactly once in the bilinear contraction.
     *
     * A specialized kernel contracts the two complex coefficient vectors
     * directly.  The fallback applies the prepared operator to the source
     * vector into a small per-mode temporary and then contracts that result
     * with the target vector.  The temporary is deliberately not a mesh-sized
     * strain field: it exists only while this mode is being reduced.
     */
    LIBEWALD_HOST_DEVICE void accumulate(std::size_t row, std::size_t term, value_type& value) const
    {
        const auto mode = row * block_size + term;
        if (mode >= count) return;
        const auto point = points[mode];
        Source     real{}, imaginary{};
        for (std::size_t c = 0; c < Source::size; ++c)
        {
            real.data()[c]      = source.real(c * grid_points + point);
            imaginary.data()[c] = source.imaginary(c * grid_points + point);
        }
        if constexpr (PreparedReciprocalStrainKernel<Kernel>)
        {
            Target tr{}, ti{};
            for (std::size_t c = 0; c < Target::size; ++c)
            {
                tr.data()[c] =
                    scales[mode] * weights.data()[c] * target.real(c * grid_points + point);
                ti.data()[c] =
                    scales[mode] * weights.data()[c] * target.imaginary(c * grid_points + point);
            }
            const auto response = operators[mode].contract(real, imaginary, tr, ti);
            for (std::size_t ab = 0; ab < 9; ++ab) value.data()[ab] += response.data()[ab];
            return;
        }
        else
        {
            static_assert(std::same_as<Source, typename Kernel::source_type> &&
                              std::same_as<Target, typename Kernel::result_type>,
                          "A custom reciprocal-strain target requires a prepared bilinear "
                          "operator");
            // Split-complex application retains imaginary odd-rank interactions.
            // This temporary is per mode, never a strain-result mesh.
            const auto response = operators[mode].apply(real, imaginary);
            for (std::size_t c = 0; c < Target::size; ++c)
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

    /** Store one block's partial 3-by-3 strain tensor. */
    LIBEWALD_HOST_DEVICE void store(std::size_t row, const value_type& value) const
    {
        partial[row] = value;
    }
};
template <class Real>
struct SumStrainBlocks
{
    using value_type = Tensor<Real, 3, 3>;
    const value_type* partial;
    value_type*       output;

    /** Add all per-block tensors into the single global reciprocal tensor. */
    LIBEWALD_HOST_DEVICE void accumulate(std::size_t, std::size_t term, value_type& value) const
    {
        for (std::size_t ab = 0; ab < 9; ++ab) value.data()[ab] += partial[term].data()[ab];
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t, const value_type& value) const { *output = value; }
};
}  // namespace detail

/**
 * @brief Prepared direct Fourier-space contraction of the global PME strain.
 *
 * For the active modes selected by the mesh parameters this class evaluates
 * the discrete reciprocal response in the form
 *
 * @f[
 * R_{ab}=\operatorname{Re}\sum_{\mathbf{k}}
 * \frac{c(\mathbf{k})}{V}\,
 * \widehat{T}(\mathbf{k})^*\,
 * D_{ab}K(\mathbf{k})\,\widehat{S}(\mathbf{k}).
 * @f]
 *
 * `S` is the source mesh spectrum, `T` is the target spectrum, `c` is the
 * mesh assignment/window correction, and `V` is the cell volume.  The
 * derivative operator `D_ab K` includes the cell dependence prescribed by
 * `StrainKernel`; it is not a continuum replacement for the implemented PME
 * operator.  Optional component weights multiply the target channels before
 * this contraction.
 *
 * Both spectra are unnormalized forward FFTs using the same mesh convention.
 * There is no additional mesh-size divisor and no extra factor for conjugate
 * modes: the prepared mode list contains each active point of the full
 * complex grid exactly once.  `ReciprocalStrainTraits<Kernel>` defines the
 * source and target layouts.  Its default target is `Kernel::result_type`,
 * while a kernel may specialize the traits for a different target basis.
 *
 * The result is the derivative of the discrete mesh energy at fixed
 * fractional particle positions, Cartesian source and target coefficients,
 * mesh dimensions, kernel parameters, and active-mode set.  Under that
 * derivative the window correction is constant.  Deformation of moments,
 * application-specific energy signs, the virial sign convention, and any
 * pair-counting factor remain the caller's responsibility.  In particular,
 * this class applies no one-half factor and does not transpose strain indices.
 * The local strain-field API remains available for callers that need fields at
 * individual particles rather than only their global contraction.
 *
 * Prepare once per cell/kernel/mesh, and allocate a workspace per concurrent use.
 * The executor owns scratch placement; evaluate_into queues no inverse FFT,
 * particle gather, allocation, or host synchronization.
 */
template <StrainKernel       Kernel,
          SumExecutionPolicy Executor,
          MeshInterpolation  Interpolation =
              BSplineMeshInterpolation<8, libewald::detail::kernel_scalar_t<Kernel>>>
class PreparedReciprocalStrain
{
    using Traits     = ReciprocalStrainTraits<Kernel>;
    using Real       = libewald::detail::kernel_scalar_t<Kernel>;
    using Memory     = libewald::execution::Memory<Executor>;
    using Derivative = StrainDerivativeKernel<Kernel>;
    using Operator   = typename libewald::detail::ReciprocalStrainPreparation<Kernel>::type;
    using Task       = libewald::detail::ReciprocalStrainReduction<Kernel, Executor>;
    using Target     = typename Traits::target_type;
    using Weights    = typename Traits::weights_type;
    // Cell and grid identify the discrete Fourier problem and are also used
    // to reject spectra prepared for a different mesh or periodic box.
    PeriodicCell<Real> cell_;
    GridShape          grid_;
    // The wrapped kernel owns the analytic derivative and contraction rules.
    Derivative derivative_;
    // Target-channel factors (multiplicities or a uniform physical prefactor).
    Weights                                                           weights_;
    ParticleMeshParameters<Real>                                      parameters_;
    Interpolation                                                     interpolation_;
    std::shared_ptr<const libewald::mesh::MeshWindow<Real, Executor>> window_;
    // Device/host-resident data for the active modes only.  The three buffers
    // have matching entries: operator, full-grid point index, and scale.
    typename Memory::template Buffer<Operator>    operators_;
    typename Memory::template Buffer<std::size_t> points_;
    typename Memory::template Buffer<Real>        scales_;
    // Shared identity also survives moves of the prepared object.  It prevents
    // a workspace made for one cell/operator preparation from being reused
    // with another preparation that happens to have the same buffer sizes.
    std::shared_ptr<const int> identity_ = std::make_shared<const int>(0);

   public:
    /** @brief Kernel-launch task; public because CUDA requires accessible task types. */
    struct PrepareOperators
    {
        typename Memory::template Capture<Derivative> derivative;
        const Tensor<Real, 3>*                        wavevectors;
        Operator*                                     operators;

        LIBEWALD_HOST_DEVICE void operator()(std::size_t index) const
        {
            operators[index] = libewald::detail::ReciprocalStrainPreparation<Kernel>::prepare(
                derivative, wavevectors[index]);
        }
    };

   private:
    /**
     * Check the layout and cell metadata required by the prepared reduction.
     *
     * The component count is representation-dependent: it is taken from the
     * reciprocal-strain traits for the source and from the selected target
     * type for the target.  Coefficients are stored component-major, with one
     * full or half spectral grid per component.  The cell check prevents combining
     * Fourier coefficients generated for different reciprocal wavevectors.
     */
    void validate_spectrum(const MeshSpectrum<Real>& spectrum, std::size_t components) const
    {
        if (spectrum.differentiation != MeshDifferentiation::spectral ||
            spectrum.components != components || spectrum.grid.x != grid_.x ||
            spectrum.grid.y != grid_.y || spectrum.grid.z != grid_.z ||
            (spectrum.transform != FftTransform::complex &&
             spectrum.transform != FftTransform::real) ||
            spectrum.coefficients.size() !=
                components * spectral_grid(grid_, spectrum.transform).point_count())
            throw std::invalid_argument("Reciprocal strain spectrum layout mismatch");
        for (std::size_t c = 0; c < 9; ++c)
            if (spectrum.cell.lattice().data()[c] != cell_.lattice().data()[c])
                throw std::invalid_argument("Reciprocal strain spectrum cell mismatch");
    }

   public:
    /** The nine global Cartesian strain components in row-major storage. */
    using result_type = Tensor<Real, 3, 3>;

    /**
     * @brief Executor-resident partial sums for one evaluation.
     *
     * The first reduction writes one tensor for each block of active Fourier
     * modes.  The second reduction combines those tensors into the caller's
     * result.  A workspace is tied to the preparation that created it and
     * must not be used concurrently by two evaluations.
     */
    struct Workspace
    {
       private:
        friend class PreparedReciprocalStrain;
        // Preparation identity used to reject workspaces from another object.
        std::shared_ptr<const int> identity;
        // One partial 3-by-3 tensor per block of active modes.
        typename Memory::template Buffer<result_type> partial;
        Workspace(std::shared_ptr<const int> id, std::size_t blocks, const Executor& e)
            : identity(std::move(id)), partial(Memory::template allocate<result_type>(blocks, e))
        {
        }

       public:
        Workspace(Workspace&&)            = default;
        Workspace& operator=(Workspace&&) = default;
    };

    /**
     * @brief Prepare the per-mode reciprocal strain operators and target weights.
     *
     * `parameters.grid` and `parameters.cutoffs.reciprocal_space` determine
     * the mesh and the active Fourier modes.  `cell` supplies the reciprocal
     * wavevectors, volume, and metadata against which input spectra are
     * checked.  `kernel` supplies the reciprocal strain response and its
     * source convention.  `interpolation` supplies the same assignment/window
     * correction used to build the spectra.  The preparation uploads only the
     * active operators, mode indices, and correction/volume scales; it does
     * not perform an FFT.
     *
     * `weights` are target-component weights.  Packed source multiplicities
     * remain part of the kernel's source convention, so target multiplicities
     * and any uniform target prefactor must be placed in `weights` exactly
     * once.  `e` controls where the prepared data is allocated.
     */
    /**
     * @param cell Periodic cell used for reciprocal wavevectors and volume.
     * @param parameters Mesh dimensions and reciprocal cutoff defining the
     *        active full-grid Fourier modes.
     * @param kernel Kernel whose source/target conventions and analytic strain
     *        operators are used for every active mode.
     * @param weights Target-channel factors applied during the contraction;
     *        they are not applied to the source spectrum.
     * @param interpolation Assignment/window policy used to compute the mesh
     *        correction for each active mode.
     * @param e Executor where prepared buffers are allocated.
     * @param transform Prepare all modes, or only the half-spectrum with conjugate
     *        multiplicities. The latter requires Hermitian spectra/operators.
     */
    PreparedReciprocalStrain(PeriodicCell<Real>           cell,
                             ParticleMeshParameters<Real> parameters,
                             Kernel                       kernel,
                             Weights                      weights,
                             Interpolation                interpolation,
                             const Executor&              e,
                             FftTransform                 transform = FftTransform::complex)
        : PreparedReciprocalStrain(cell,
                                   parameters,
                                   std::move(kernel),
                                   weights,
                                   std::move(interpolation),
                                   e,
                                   {},
                                   transform)
    {
    }

    /** @brief Refresh cell-dependent modes/operators, retaining interpolation corrections.
     * Finish outstanding evaluations first and recreate workspaces afterwards.
     */
    void update_cell(PeriodicCell<Real> cell, const Executor& e)
    {
        Memory::validate(operators_, e);
        e.synchronize();
        auto updated = PreparedReciprocalStrain(cell,
                                                parameters_,
                                                derivative_.kernel(),
                                                weights_,
                                                interpolation_,
                                                e,
                                                window_,
                                                window_->transform);
        *this        = std::move(updated);
    }

   private:
    PreparedReciprocalStrain(
        PeriodicCell<Real>                                                cell,
        ParticleMeshParameters<Real>                                      parameters,
        Kernel                                                            kernel,
        Weights                                                           weights,
        Interpolation                                                     interpolation,
        const Executor&                                                   e,
        std::shared_ptr<const libewald::mesh::MeshWindow<Real, Executor>> window,
        FftTransform                                                      transform)
        : cell_(cell),
          grid_(parameters.grid),
          derivative_(std::move(kernel)),
          weights_(weights),
          parameters_(parameters),
          interpolation_(std::move(interpolation)),
          window_(std::move(window))
    {
        if (!window_)
            window_ = std::make_shared<const libewald::mesh::MeshWindow<Real, Executor>>(
                grid_, interpolation_, e, transform);
        std::vector<Tensor<Real, 3>> wavevectors;
        std::vector<std::size_t>     points;
        const auto                   corrections =
            libewald::mesh::prepare_mesh_modes(cell_,
                                               grid_,
                                               parameters.cutoffs.reciprocal_space,
                                               *window_,
                                               e,
                                               [&](std::size_t point, const auto& k)
                                               {
                                                   points.push_back(point);
                                                   wavevectors.push_back(k);
                                               });
        operators_ = libewald::mesh::allocate_prepared_modes<Operator>(
            points.size(),
            e,
            [&]
            {
                return libewald::detail::ReciprocalStrainPreparation<Kernel>::prepare(
                    derivative_, wavevectors.front());
            });
        std::vector<Real> scales(points.size());
        for (std::size_t index = 0; index < points.size(); ++index)
            scales[index] = corrections[points[index]] / cell_.volume();
        if (transform == FftTransform::real)
        {
            const auto half_z = grid_.z / 2 + 1;
            for (std::size_t i = 0; i < points.size(); ++i)
            {
                const auto z = points[i] % half_z;
                if (z != 0 && !(grid_.z % 2 == 0 && z == grid_.z / 2)) scales[i] *= Real{2};
                points[i] = (points[i] / half_z) * grid_.z + z;
            }
        }
        if constexpr (HostExecutionPolicy<Executor>)
            libewald::mesh::prepare_modes(
                points.size(),
                e,
                PrepareOperators{derivative_, wavevectors.data(), operators_.data()});
        else
        {
            auto device_wavevectors = Memory::upload(std::move(wavevectors), e);
            libewald::mesh::prepare_modes(
                points.size(),
                e,
                PrepareOperators{derivative_, device_wavevectors.data(), operators_.data()});
        }
        points_ = Memory::upload(std::move(points), e);
        scales_ = Memory::upload(std::move(scales), e);
    }

   public:
    /**
     * @brief Allocate partial sums for one evaluation of this preparation.
     *
     * The allocation has one tensor for each block of `block_size` active
     * modes.  Reuse it across evaluations with the same preparation, but keep
     * separate workspaces for concurrent evaluations.
     */
    /**
     * @param e Executor where the partial-sum buffer is allocated.  It must be
     *        compatible with the executor used by evaluate_into.
     */
    Workspace make_workspace(const Executor& e) const
    {
        return Workspace(identity_, (points_.size() + Task::block_size - 1) / Task::block_size, e);
    }

    /**
     * @brief Queue a direct Fourier-space reduction into one global tensor.
     *
     * The output is overwritten.  `source` and `target` must be forward
     * spectra with the component layouts selected by `ReciprocalStrainTraits`,
     * and must have been produced with compatible assignment/interpolation
     * rules, cell, and grid.  `work` must belong to this preparation.  All
     * spectra, the workspace, and `output` must remain valid until queued work
     * using `e` has completed.
     *
     * The operation performs a mode-wise complex contraction followed by two
     * executor reductions.  It does not create reciprocal strain fields,
     * perform inverse FFTs, interpolate to particles, allocate temporary mesh
     * arrays, or synchronize the host.  The returned tensor is the raw
     * reciprocal derivative; callers apply their energy/virial sign and any
     * physical pair-counting convention at the point where those conventions
     * are known.
     */
    /**
     * @param source Component-major full or half spectrum per source component.
     * @param target Component-major full or half spectrum per target component.
     *        Its storage layout may differ from the source layout.
     * @param output Destination for the nine raw reciprocal strain derivatives
     *        in row-major `(a,b)` order.
     * @param work Workspace returned by make_workspace for this preparation.
     * @param e Executor on which the two reductions are queued.
     */
    void evaluate_into(const MeshSpectrum<Real>& source,
                       const MeshSpectrum<Real>& target,
                       result_type*              output,
                       Workspace&                work,
                       const Executor&           e) const
    {
        validate_spectrum(source, Traits::source_type::size);
        validate_spectrum(target, Target::size);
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
                          source,
                          target,
                          work.partial.data()});
        e.reduce_sum(1,
                     work.partial.size(),
                     libewald::detail::SumStrainBlocks<Real>{work.partial.data(), output});
    }
};
}  // namespace libewald
