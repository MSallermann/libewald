#pragma once
/** @file ewald/evaluation/plan.hpp
 * @brief Runtime-sized field evaluation with shared reciprocal work.
 *
 * Application reading order: FieldKernel describes one requested field;
 * PreparedPlan constructors bind kernels and geometry; make_workspace() allocates
 * mutable scratch; evaluate_into() runs one contribution or the complete sum.
 * See examples/prepared_plan.cpp for the full call sequence and
 * ewald/evaluation/field.hpp for the borrowed inputs and outputs.
 *
 * Implementation reading order: start at PreparedPlan::evaluate_into(), then
 * follow its stage calls into ewald/evaluation/dispatch.hpp (KernelModel).
 * ewald/evaluation/state.hpp prepares geometry/operators; Workspace holds the
 * mutable storage. include/libewald/README.md traces the direct and PME
 * branches to their numerical tasks. Reciprocal accumulators and retained source
 * spectra extend this ordinary evaluation path.
 */
#include <functional>
#include <initializer_list>
#include <libewald/ewald/evaluation/accumulator.hpp>
#include <libewald/ewald/evaluation/config.hpp>
#include <libewald/ewald/evaluation/dispatch.hpp>
#include <libewald/ewald/mesh/parameters.hpp>
#include <libewald/ewald/mesh/spectrum.hpp>
#include <libewald/execution/host.hpp>
#include <limits>

namespace libewald
{
namespace evaluation
{
struct KernelAccess;
}
/** @brief A compiled kernel in a runtime-sized list of requested fields.
 * Construct directly from any complete Ewald kernel. The wrapper owns the kernel;
 * copies share its immutable implementation. Numerical loops remain specialized
 * for the concrete type. CUDA instantiations must be compiled with nvcc.
 */
template <std::floating_point Real          = double,
          SumExecutionPolicy  Executor      = OpenMPExecutor,
          MeshInterpolation   Interpolation = DynamicBSplineInterpolation<Real>>
class FieldKernel
{
    using Interface = libewald::evaluation::KernelInterface<Real, Executor, Interpolation>;
    std::shared_ptr<const Interface> implementation_;
    template <std::floating_point R, SumExecutionPolicy E, class B, MeshInterpolation I>
    friend class PreparedPlan;
    friend struct libewald::evaluation::KernelAccess;
    explicit FieldKernel(std::shared_ptr<const Interface> implementation)
        : implementation_(std::move(implementation))
    {
    }

   public:
    /// @brief Own a compiled kernel of the selected precision and executor.
    template <libewald::summation::EwaldSummationKernel K>
        requires std::same_as<libewald::detail::kernel_scalar_t<K>, Real>
    FieldKernel(K kernel)
        : implementation_(
              std::make_shared<libewald::evaluation::KernelModel<K, Executor, Interpolation>>(
                  std::move(kernel)))
    {
    }
    /// @brief Minimum interpolation order, or zero when the strategy is unsupported.
    std::size_t minimum_spline_order(MeshDifferentiation mode) const
    {
        switch (mode)
        {
            case MeshDifferentiation::spectral:
                return 1;
            case MeshDifferentiation::mesh_weights:
                return implementation_->minimum_mesh_weight_spline_order();
        }
        throw std::invalid_argument("Invalid mesh differentiation");
    }
    /// @brief Tensor shape accepted by this kernel (without the particle axis).
    std::span<const std::size_t> source_shape() const { return implementation_->source_shape(); }
    /// @brief Tensor shape produced by this kernel (without the particle axis).
    std::span<const std::size_t> result_shape() const { return implementation_->result_shape(); }
};
namespace evaluation
{
struct KernelAccess
{
    template <class R, class E, class I>
    static FieldKernel<R, E, I> wrap(std::shared_ptr<const KernelInterface<R, E, I>> p)
    {
        return FieldKernel<R, E, I>(std::move(p));
    }
};
}  // namespace evaluation

/** @brief One or more output fields, with a field count fixed at preparation time.
 * Kernels must have the same source tensor type; output shapes may differ.
 * Direct evaluation shares structure factors. PME shares assignment/forward FFT
 * and batches the inverse transforms. Each field retains its own compiled operator.
 * No executor/stream is retained. Use make_workspace() once per concurrent
 * evaluation; field views and contexts remain caller-owned.
 */
template <std::floating_point Real        = double,
          SumExecutionPolicy  Executor    = OpenMPExecutor,
          class Backend                   = NoFft,
          MeshInterpolation Interpolation = DynamicBSplineInterpolation<Real>>
class PreparedPlan
{
    static_assert(std::same_as<Real, typename Interpolation::scalar_type>);
    static_assert(std::same_as<Backend, NoFft> || FftBackendFor<Backend, Executor>);
    using Interface = libewald::evaluation::KernelInterface<Real, Executor, Interpolation>;
    using G         = libewald::evaluation::Geometry<Real, Executor, Interpolation>;
    using Mesh      = libewald::evaluation::Mesh<Backend, Executor>;
    using State     = libewald::evaluation::PreparedState<Real, Executor, Interpolation>;
    EwaldCutoffs<Real>                            cutoffs_;
    GridShape                                     grid_{};
    Interpolation                                 interpolation_;
    MeshDifferentiation                           differentiation_ = MeshDifferentiation::spectral;
    std::vector<std::size_t>                      offsets_;
    std::shared_ptr<State>                        state_;
    std::shared_ptr<Mesh>                         mesh_;
    std::vector<std::shared_ptr<const Interface>> prototypes_;
    std::size_t                                   prepare_kernels(
        const std::vector<FieldKernel<Real, Executor, Interpolation>>& kernels)
    {
        if (kernels.empty()) throw std::invalid_argument("At least one output kernel is required");
        std::size_t components = 0;
        for (const auto& kernel : kernels)
        {
            if (!kernel.implementation_) throw std::invalid_argument("Empty kernel");
            if (!std::ranges::equal(kernel.source_shape(), kernels.front().source_shape()))
                throw std::invalid_argument("Kernels must accept the same source tensor type");
            if (differentiation_ == MeshDifferentiation::mesh_weights &&
                kernel.implementation_->mesh_map_signature(true) !=
                    kernels.front().implementation_->mesh_map_signature(true))
                throw std::invalid_argument(
                    "Shared source FFT requires identical source differential maps");
            offsets_.push_back(components);
            const auto count = kernel.implementation_->mesh_result_components(differentiation_);
            if (count > SIZE_MAX - components)
                throw std::length_error("Combined output size overflows size_t");
            components += count;
            prototypes_.push_back(kernel.implementation_);
        }
        return components;
    }

    std::shared_ptr<State> prepare_updated_state(PeriodicCell<Real> cell, const Executor& e) const
    {
        state_->validate(e);
        if constexpr (!std::same_as<Backend, NoFft>)
            if (mesh_) mesh_->validate(e);
        e.synchronize();
        return std::make_shared<State>(
            cell,
            cutoffs_,
            grid_,
            interpolation_,
            prototypes_,
            e,
            libewald::evaluation::PreparationOptions{
                (bool(mesh_) ? libewald::evaluation::PreparationMode::mesh
                             : libewald::evaluation::PreparationMode::direct),
                state_->geometry.transform,
                differentiation_},
            state_->geometry.window);
    }

   public:
    /** @brief Mutable scratch for one evaluation; no particle-sized storage.
     * Retains its preparation state. Pass it to update_cell() to reuse FFT storage,
     * or create a new workspace after updating only the plan;
     * a stale workspace is rejected before any output is written. CUDA buffers
     * must not be destroyed while queued work is outstanding.
     */
    class Workspace
    {
        friend class PreparedPlan;
        std::shared_ptr<const State>                                          state;
        std::shared_ptr<const Mesh>                                           mesh;
        std::vector<std::unique_ptr<libewald::evaluation::Scratch<Executor>>> scratch;
        std::unique_ptr<libewald::evaluation::MeshWork<Backend, Executor>>    fft;
        bool spectrum_ready = false;
        Workspace(const PreparedPlan& p, const Executor& e) : state(p.state_), mesh(p.mesh_)
        {
            state->validate(e);
            if constexpr (!std::same_as<Backend, NoFft>)
                if (mesh)
                {
                    mesh->validate(e);
                    fft = std::make_unique<libewald::evaluation::MeshWork<Backend, Executor>>(*mesh,
                                                                                              e);
                }
            for (const auto& k : state->kernels)
                scratch.push_back(k->make_scratch(state->geometry, bool(mesh), scratch.empty(), e));
        }

       public:
        /// @brief Transfer independent scratch ownership.
        Workspace(Workspace&&) = default;
        /// @brief Replace scratch; finish outstanding uses of the old storage first.
        Workspace& operator=(Workspace&&)      = default;
        Workspace(const Workspace&)            = delete;
        Workspace& operator=(const Workspace&) = delete;
    };
    /** @brief Bound PME plans sharing one inverse transform and gather.
     * Bindings retain cell-specific plan states. Rebind after updating any cell.
     * Source shapes may differ; output layouts, cell, grid and interpolation must
     * match. Calls on a workspace must be ordered on the same executor/stream.
     */
    using ReciprocalAccumulator =
        libewald::evaluation::ReciprocalAccumulator<Real, Executor, Backend, Interpolation>;

    /** @brief Bind this plan and additional source plans to a shared inverse FFT.
     * Stateful interpolation policies must support equality comparison; stateless
     * policies are compatible by type. Kernels may declare reciprocal_output_layout
     * as a common tag promising identical output semantics and ordering. Otherwise
     * result_layout is used when available, or the concrete kernel type.
     */
    ReciprocalAccumulator make_reciprocal_accumulator(
        std::initializer_list<std::reference_wrapper<const PreparedPlan>> others = {}) const
        requires(!std::same_as<Backend, NoFft>)
    {
        if (!mesh_) throw std::invalid_argument("Reciprocal accumulation requires PME");
        const auto validate_capability = [](const PreparedPlan& p)
        {
            for (const auto& kernel : p.prototypes_)
                if (!kernel->supports_reciprocal_accumulation())
                    throw std::invalid_argument("Kernel does not support reciprocal accumulation");
        };
        validate_capability(*this);
        for (const PreparedPlan& other : others) validate_capability(other);
        auto binding     = std::make_shared<typename ReciprocalAccumulator::Binding>();
        binding->mesh    = mesh_;
        binding->offsets = offsets_;
        binding->states.push_back(state_);
        for (const PreparedPlan& other : others)
        {
            bool interpolation_matches = false;
            if constexpr (requires {
                              {
                                  interpolation_ == other.interpolation_
                              } -> std::convertible_to<bool>;
                          })
                interpolation_matches = interpolation_ == other.interpolation_;
            else if constexpr (std::is_empty_v<Interpolation>)
                interpolation_matches = true;
            const auto& a = cell().lattice();
            const auto& b = other.cell().lattice();
            if (!other.mesh_ || grid_.x != other.grid_.x || grid_.y != other.grid_.y ||
                grid_.z != other.grid_.z || mesh_->transform() != other.mesh_->transform() ||
                !interpolation_matches || !std::equal(a.data(), a.data() + 9, b.data()) ||
                field_count() != other.field_count() || differentiation_ != other.differentiation_)
                throw std::invalid_argument("Incompatible reciprocal accumulation geometry");
            for (std::size_t i = 0; i < field_count(); ++i)
                if (state_->kernels[i]->reciprocal_output_layout() !=
                        other.state_->kernels[i]->reciprocal_output_layout() ||
                    !std::ranges::equal(state_->kernels[i]->result_shape(),
                                        other.state_->kernels[i]->result_shape()) ||
                    (differentiation_ == MeshDifferentiation::mesh_weights &&
                     state_->kernels[i]->mesh_map_signature(false) !=
                         other.state_->kernels[i]->mesh_map_signature(false)))
                    throw std::invalid_argument("Incompatible reciprocal output layout");
            binding->states.push_back(other.state_);
        }
        return ReciprocalAccumulator(std::move(binding));
    }

    /** @brief Sum scalar potentials before expanding the common output spectra.
     * The kernels must explicitly support reciprocal_potential(), potential_expansion(k)
     * and a common potential_expansion_sign(). Source FFTs are retained for virials.
     * Preparation is cell-specific; rebind after updating a source plan's cell.
     */
    ReciprocalAccumulator make_factored_reciprocal_accumulator(
        std::initializer_list<std::reference_wrapper<const PreparedPlan>> others,
        const Executor&                                                   e) const
        requires(!std::same_as<Backend, NoFft>)
    {
        auto ordinary = make_reciprocal_accumulator(others);
        // Intermediate channels are already compact in weight-differentiated PME.
        if (differentiation_ == MeshDifferentiation::mesh_weights) return ordinary;
        auto binding =
            std::make_shared<typename ReciprocalAccumulator::Binding>(*ordinary.binding_);
        const auto append = [&](const PreparedPlan& p)
        {
            for (std::size_t i = 0; i < field_count(); ++i)
                if (prototypes_[i]->potential_expansion_sign() !=
                    p.prototypes_[i]->potential_expansion_sign())
                    throw std::invalid_argument("Incompatible potential expansion conventions");
            binding->potentials.push_back(std::make_shared<State>(
                p.cell(),
                p.cutoffs_,
                p.grid_,
                p.interpolation_,
                p.prototypes_,
                e,
                libewald::evaluation::PreparationOptions{
                    (binding->potentials.empty()
                         ? libewald::evaluation::PreparationMode::potential_expansion
                         : libewald::evaluation::PreparationMode::factored_potential),
                    p.mesh_->transform(),
                    MeshDifferentiation::spectral},
                p.state_->geometry.window));
        };
        append(*this);
        for (const PreparedPlan& p : others) append(p);
        return ReciprocalAccumulator(std::move(binding));
    }

    /** @brief Forward-transform this source and add its reciprocal field spectrum.
     * The source spectrum remains available for reciprocal virials. Uses the
     * source workspace's result grid as temporary storage for ordinary accumulators;
     * factored accumulators use scalar potential scratch instead. Both preserve
     * optimized batched kernel operators. No inverse transform or gather is run.
     * The optional scale weights the output contribution without modifying the
     * retained source spectrum (for example, source-rank normalization factors).
     */
    void accumulate_reciprocal(const FieldView<const Real>&               positions,
                               const FieldView<const Real>&               sources,
                               Workspace&                                 work,
                               typename ReciprocalAccumulator::Workspace& sum,
                               const Executor&                            e,
                               Real                                       scale = Real{1}) const
        requires(!std::same_as<Backend, NoFft>)
    {
        if (!sum.accumulating ||
            std::find(sum.binding->states.begin(), sum.binding->states.end(), state_) ==
                sum.binding->states.end())
            throw std::invalid_argument("Plan is unbound or accumulator was not cleared");
        sum.validate(e);
        assign_source_spectrum(positions, sources, work, e);
        accumulate_reciprocal_from_spectrum(source_spectrum(work), work, sum, e, scale);
    }

    /** @brief Accumulate a retained source FFT without assignment or forward transforms.
     * The producer must use the same assignment policy, source representation and
     * normalization as this plan. Grid, cell, layout and component count are checked.
     * Coefficients are copied into this workspace, retaining its usual independent
     * lifetime and source_spectrum() access for virials. Identical storage is reused.
     * On CUDA the borrow must reside on the same device, with producer completion
     * ordered before this executor's work. No host staging or synchronization is used.
     */
    void accumulate_reciprocal_from_spectrum(const MeshSpectrum<Real>&                  spectrum,
                                             Workspace&                                 work,
                                             typename ReciprocalAccumulator::Workspace& sum,
                                             const Executor&                            e,
                                             Real scale = Real{1}) const
        requires(!std::same_as<Backend, NoFft>)
    {
        if (!sum.accumulating ||
            std::find(sum.binding->states.begin(), sum.binding->states.end(), state_) ==
                sum.binding->states.end())
            throw std::invalid_argument("Plan is unbound or accumulator was not cleared");
        if (!mesh_ || work.state != state_ || work.mesh != mesh_)
            throw std::invalid_argument("Spectrum workspace requires the current PME plan");
        if (spectrum.grid.x != grid_.x || spectrum.grid.y != grid_.y ||
            spectrum.grid.z != grid_.z || spectrum.transform != mesh_->transform() ||
            spectrum.components != mesh_->forward.batch_size() ||
            spectrum.differentiation != differentiation_ ||
            !std::ranges::equal(spectrum.source_map_signature, state_->source_map_signature) ||
            spectrum.coefficients.size() !=
                spectrum.components * state_->geometry.spectral_points())
            throw std::invalid_argument("Reciprocal source spectrum layout mismatch");
        for (std::size_t i = 0; i < 9; ++i)
            if (spectrum.cell.lattice().data()[i] != cell().lattice().data()[i])
                throw std::invalid_argument("Reciprocal source spectrum cell mismatch");
        sum.validate(e);
        state_->validate(e);
        mesh_->validate(e);
        work.fft->validate(e);
        auto input = work.fft->source_grid().view();
        if (input.data() != spectrum.coefficients.data())
            e.for_each(spectrum.coefficients.size(),
                       libewald::mesh::CopyMeshSpectrum<Real>{input, spectrum.coefficients});
        work.spectrum_ready = true;
        const auto points   = state_->geometry.spectral_points();
        if (!sum.binding->potentials.empty())
        {
            const auto index =
                std::find(sum.binding->states.begin(), sum.binding->states.end(), state_) -
                sum.binding->states.begin();
            const auto& potential = *sum.binding->potentials[index];
            potential.validate(e);
            for (std::size_t i = 0; i < field_count(); ++i)
                potential.kernels[i]->potential_modes(
                    potential.geometry,
                    work.fft->source_grid().view(),
                    sum.temporary.view().subview(i * points, points),
                    e);
            e.for_each(sum.potential.size(),
                       libewald::mesh::AccumulateMeshSpectrum<Real, false>{
                           sum.potential.view(), sum.temporary.view(), scale});
            return;
        }
        auto& output = work.fft->result_grid();
        for (std::size_t i = 0; i < field_count(); ++i)
            state_->kernels[i]->modes(
                state_->geometry,
                work.fft->source_grid().view(),
                output.view().subview(offsets_[i] * points,
                                      state_->kernels[i]->result_components() * points),
                e);
        e.for_each(output.size(),
                   libewald::mesh::AccumulateMeshSpectrum<Real, false>{
                       sum.spectrum.view(), output.view(), scale});
    }

    /// @brief Prepare direct Ewald for a runtime-sized kernel list.
    PreparedPlan(PeriodicCell<Real>                                             cell,
                 EwaldCutoffs<Real>                                             cutoffs,
                 const std::vector<FieldKernel<Real, Executor, Interpolation>>& kernels,
                 const Executor&                                                e)
        : cutoffs_(cutoffs)
    {
        prepare_kernels(kernels);
        state_ = std::make_shared<State>(
            cell,
            cutoffs_,
            grid_,
            interpolation_,
            prototypes_,
            e,
            libewald::evaluation::PreparationOptions{libewald::evaluation::PreparationMode::direct,
                                                     FftTransform::complex,
                                                     MeshDifferentiation::spectral});
    }
    /// @brief Prepare PME; interpolation and FFT backend remain replaceable policies.
    PreparedPlan(PeriodicCell<Real>                                             cell,
                 ParticleMeshParameters<Real>                                   parameters,
                 const std::vector<FieldKernel<Real, Executor, Interpolation>>& kernels,
                 Backend                                                        backend,
                 Interpolation                                                  interpolation,
                 const Executor&                                                e)
        requires(!std::same_as<Backend, NoFft>)
        : cutoffs_{parameters.cutoffs.real_space, parameters.cutoffs.reciprocal_space},
          grid_(parameters.grid),
          interpolation_(std::move(interpolation)),
          differentiation_(parameters.differentiation)
    {
        if (differentiation_ != MeshDifferentiation::spectral &&
            differentiation_ != MeshDifferentiation::mesh_weights)
            throw std::invalid_argument("Invalid mesh differentiation method");
        const auto  results = prepare_kernels(kernels);
        std::size_t sources = 1;
        for (auto n : kernels.front().source_shape())
        {
            if (!n || sources > SIZE_MAX / n)
                throw std::length_error("Source tensor size overflows");
            sources *= n;
        }
        sources = prototypes_.front()->mesh_source_components(differentiation_);
        mesh_   = std::make_shared<Mesh>(grid_, sources, results, std::move(backend), e);
        state_  = std::make_shared<State>(
            cell,
            cutoffs_,
            grid_,
            interpolation_,
            prototypes_,
            e,
            libewald::evaluation::PreparationOptions{
                libewald::evaluation::PreparationMode::mesh, mesh_->transform(), differentiation_},
            nullptr);
    }
    /// @brief Allocate independent scratch outside the evaluation loop.
    Workspace make_workspace(const Executor& e) const { return Workspace(*this, e); }
    /** @brief Borrow the most recently assigned source spectrum without copying.
     * Only available after a reciprocal evaluation or assign_source_spectrum().
     * Local stages leave the spectrum intact. The borrow expires on the next
     * reciprocal assignment, cell update, or workspace destruction. On CUDA,
     * consume on the same stream or explicitly establish stream ordering.
     */
    MeshSpectrum<Real> source_spectrum(const Workspace& work) const
        requires(!std::same_as<Backend, NoFft>)
    {
        if (!mesh_ || work.state != state_ || work.mesh != mesh_ || !work.spectrum_ready)
            throw std::invalid_argument("No current source spectrum in this workspace");
        const auto& buffer = std::as_const(work.fft->source_grid());
        return {buffer.view(),
                cell(),
                grid_,
                mesh_->forward.batch_size(),
                mesh_->transform(),
                differentiation_,
                state_->source_map_signature};
    }

    /** @brief Assign and forward-transform sources without evaluating fields.
     * This is also the adjoint of interpolation for target coefficients whose
     * shape matches this plan's source shape. Use a separate workspace when
     * source and target spectra must coexist. No inverse transform is executed.
     */
    void assign_source_spectrum(const FieldView<const Real>& positions,
                                const FieldView<const Real>& sources,
                                Workspace&                   work,
                                const Executor&              e) const
        requires(!std::same_as<Backend, NoFft>)
    {
        (void)positions.template as<3>();
        if (positions.size() != sources.size() ||
            !std::ranges::equal(sources.shape(), state_->kernels[0]->source_shape()))
            throw std::invalid_argument("Source spectrum field shape mismatch");
        if (!mesh_ || work.state != state_ || work.mesh != mesh_)
            throw std::invalid_argument("Spectrum workspace requires the current PME plan");
        state_->validate(e);
        mesh_->validate(e);
        work.fft->validate(e);
        auto& input = work.fft->source_grid();
        state_->kernels[0]->scatter(
            state_->geometry,
            positions,
            sources,
            SpatialView<Real>(
                input.view().data(), grid_, mesh_->forward.batch_size(), mesh_->transform()),
            e);
        mesh_->forward.execute(input, work.fft->fft_scratch(), e);
        work.spectrum_ready = true;
    }
    /// @brief Current periodic geometry.
    const PeriodicCell<Real>& cell() const noexcept { return state_->geometry.cell; }
    /// @brief Number of requested fields.
    std::size_t field_count() const noexcept { return state_->kernels.size(); }
    /// @brief Transactionally replace cell-dependent data, retaining FFT plans.
    /// Complete outstanding work on other streams first; rebuild neighbors and workspace
    /// afterwards.
    void update_cell(PeriodicCell<Real> cell, const Executor& e)
    {
        auto state = prepare_updated_state(cell, e);
        state_     = std::move(state);
    }
    /** @brief Replace cell-dependent data and refresh one workspace, retaining FFT storage.
     * Other workspaces become stale. Rebuild neighbors before the next evaluation;
     * previously borrowed spectra are invalidated. Finish work on other streams first.
     */
    void update_cell(PeriodicCell<Real> cell, Workspace& work, const Executor& e)
    {
        if (work.state != state_ || work.mesh != mesh_)
            throw std::invalid_argument("Cell update requires the current plan workspace");
        auto state = prepare_updated_state(cell, e);
        std::vector<std::unique_ptr<libewald::evaluation::Scratch<Executor>>> scratch;
        for (const auto& kernel : state->kernels)
            scratch.push_back(
                kernel->make_scratch(state->geometry, bool(mesh_), scratch.empty(), e));
        state_              = std::move(state);
        work.state          = state_;
        work.scratch        = std::move(scratch);
        work.spectrum_ready = false;
    }
    /** @brief Evaluate a selected contribution without allocations or synchronization.
     * All bindings and workspace state are checked before output writes. Contexts
     * are required only for complete/zero-mode evaluation. Neighbor rows are used
     * only for complete/real-space evaluation. Explicit image-aware and all-pairs lists
     * are supported; no neighbor list is rebuilt implicitly. CUDA output/storage
     * must outlive queued work. Input/output aliasing is not supported.
     */
    void evaluate_into(const FieldView<const Real>&       positions,
                       const FieldView<const Real>&       sources,
                       std::span<const FieldOutput<Real>> outputs,
                       Workspace&                         work,
                       const EvaluationNeighbors&         neighbors,
                       const Executor&                    e,
                       EwaldStage                         stage = EwaldStage::complete,
                       WriteMode                          write = WriteMode::overwrite) const
    {
        if (stage > EwaldStage::zero_mode || write > WriteMode::add)
            throw std::invalid_argument("Invalid evaluation stage or write mode");
        (void)positions.template as<3>();
        if (positions.size() != sources.size() || outputs.size() != field_count())
            throw std::invalid_argument("Field counts do not match the plan");
        if (!std::ranges::equal(sources.shape(), state_->kernels[0]->source_shape()))
            throw std::invalid_argument("Source tensor shape does not match the plan");
        if (work.state != state_ || work.mesh != mesh_)
            throw std::invalid_argument("Workspace belongs to another plan or an earlier cell");
        if (stage == EwaldStage::complete || stage == EwaldStage::real_space)
            std::visit(
                [&](const auto& n)
                {
                    libewald::detail::validate_real_space_neighbors<Real>(
                        n, positions.size(), true);
                },
                neighbors);
        for (std::size_t i = 0; i < field_count(); ++i)
        {
            const auto& k = *state_->kernels[i];
            if (outputs[i].field.size() != positions.size() ||
                !std::ranges::equal(outputs[i].field.shape(), k.result_shape()))
                throw std::invalid_argument("Output tensor shape does not match the kernel");
            if (stage == EwaldStage::complete || stage == EwaldStage::zero_mode)
                k.validate_context(outputs[i].context);
            work.scratch[i]->validate(e);
        }
        state_->validate(e);
        if constexpr (!std::same_as<Backend, NoFft>)
            if (mesh_)
            {
                mesh_->validate(e);
                work.fft->validate(e);
            }
        if (positions.size() == 0)
        {
            if constexpr (!std::same_as<Backend, NoFft>)
                if (mesh_ &&
                    (stage == EwaldStage::complete || stage == EwaldStage::reciprocal_space))
                    assign_source_spectrum(positions, sources, work, e);
            return;
        }
        const auto& g     = state_->geometry;
        const auto  local = [&](EwaldStage part, WriteMode mode)
        {
            for (std::size_t i = 0; i < field_count(); ++i)
                state_->kernels[i]->local(
                    g, positions, sources, outputs[i], neighbors, part, mode, e);
        };
        if (stage == EwaldStage::complete || stage == EwaldStage::reciprocal_space)
        {
            if constexpr (!std::same_as<Backend, NoFft>)
                if (mesh_)
                {
                    auto&      input  = work.fft->source_grid();
                    auto&      output = work.fft->result_grid();
                    const auto slice  = [&](std::size_t i)
                    {
                        return output.view().subview(
                            offsets_[i] * g.spectral_points(),
                            state_->kernels[i]->result_components() * g.spectral_points());
                    };
                    state_->kernels[0]->scatter(g,
                                                positions,
                                                sources,
                                                SpatialView<Real>(input.view().data(),
                                                                  grid_,
                                                                  mesh_->forward.batch_size(),
                                                                  mesh_->transform()),
                                                e);
                    mesh_->forward.execute(input, work.fft->fft_scratch(), e);
                    work.spectrum_ready = true;
                    for (std::size_t i = 0; i < field_count(); ++i)
                        state_->kernels[i]->modes(g, input.view(), slice(i), e);
                    mesh_->backward.execute(output, work.fft->fft_scratch(), e);
                    for (std::size_t i = 0; i < field_count(); ++i)
                        state_->kernels[i]->gather(
                            g,
                            positions,
                            outputs[i].field,
                            SpatialView<Real>(slice(i).data(),
                                              grid_,
                                              state_->kernels[i]->result_components(),
                                              mesh_->transform()),
                            write,
                            e);
                }
            if (!mesh_)
            {
                const void* factors =
                    state_->kernels[0]->structure(g, positions, sources, *work.scratch[0], e);
                for (std::size_t i = 0; i < field_count(); ++i)
                    state_->kernels[i]->direct(
                        g, positions, outputs[i].field, factors, *work.scratch[i], write, e);
            }
            if (stage == EwaldStage::complete)
            {
                local(EwaldStage::real_space, WriteMode::add);
                local(EwaldStage::self, WriteMode::add);
                local(EwaldStage::zero_mode, WriteMode::add);
            }
        }
        else
            local(stage, write);
    }
};
/// @brief Infer scalar, executor and interpolation for direct evaluation.
template <class R, class E, class I>
PreparedPlan(PeriodicCell<R>, EwaldCutoffs<R>, const std::vector<FieldKernel<R, E, I>>&, const E&)
    -> PreparedPlan<R, E, NoFft, I>;
/// @brief Infer scalar, executor, interpolation and FFT backend for PME.
template <class R, class E, class I, class B>
PreparedPlan(PeriodicCell<R>,
             ParticleMeshParameters<R>,
             const std::vector<FieldKernel<R, E, I>>&,
             B,
             I,
             const E&) -> PreparedPlan<R, E, B, I>;
}  // namespace libewald
