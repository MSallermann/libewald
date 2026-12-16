#pragma once
/** @file ewald/evaluation/plan.hpp
 * @brief Runtime-sized field evaluation with shared reciprocal work.
 */
#include <libewald/detail/evaluation/dispatch.hpp>
#include <libewald/detail/evaluation/fft_workspace.hpp>
#include <libewald/ewald/evaluation/config.hpp>
#include <libewald/ewald/mesh/parameters.hpp>
#include <libewald/ewald/mesh/spectrum.hpp>
#include <libewald/execution/host.hpp>
#include <limits>

namespace libewald
{
namespace detail::evaluation
{
struct KernelAccess;
}
/** @brief Select direct Ewald without linking an FFT implementation. */
struct NoFft
{
};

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
    using Interface = detail::evaluation::KernelInterface<Real, Executor, Interpolation>;
    std::shared_ptr<const Interface> implementation_;
    template <std::floating_point R, SumExecutionPolicy E, class B, MeshInterpolation I>
    friend class PreparedPlan;
    friend struct detail::evaluation::KernelAccess;
    explicit FieldKernel(std::shared_ptr<const Interface> implementation)
        : implementation_(std::move(implementation))
    {
    }

   public:
    /// @brief Own a compiled kernel of the selected precision and executor.
    template <detail::EwaldSummationKernel K>
        requires std::same_as<detail::kernel_scalar_t<K>, Real>
    FieldKernel(K kernel)
        : implementation_(
              std::make_shared<detail::evaluation::KernelModel<K, Executor, Interpolation>>(
                  std::move(kernel)))
    {
    }
    /// @brief Tensor shape accepted by this kernel (without the particle axis).
    std::span<const std::size_t> source_shape() const { return implementation_->source_shape(); }
    /// @brief Tensor shape produced by this kernel (without the particle axis).
    std::span<const std::size_t> result_shape() const { return implementation_->result_shape(); }
};
namespace detail::evaluation
{
struct KernelAccess
{
    template <class R, class E, class I>
    static FieldKernel<R, E, I> wrap(std::shared_ptr<const KernelInterface<R, E, I>> p)
    {
        return FieldKernel<R, E, I>(std::move(p));
    }
};
template <class Backend, class Executor>
struct Mesh
{
    Backend                     backend;
    typename Backend::plan_type forward, backward;
    Mesh(GridShape grid, std::size_t sources, std::size_t results, Backend b, const Executor& e)
        : backend(std::move(b)),
          forward(backend.make_plan(grid, sources, FftDirection::forward, e)),
          backward(backend.make_plan(grid, results, FftDirection::backward, e))
    {
    }
    void validate(const Executor& e) const
    {
        forward.validate(e);
        backward.validate(e);
    }
};
template <class Executor>
struct Mesh<NoFft, Executor>
{
};
template <class Backend, class Executor>
struct MeshWork : libewald::detail::FftWorkspace<Backend, Executor>
{
    MeshWork(const Mesh<Backend, Executor>& m, const Executor& e)
        : libewald::detail::FftWorkspace<Backend, Executor>(m.backend, m.forward, m.backward, e)
    {
    }
};
template <class Executor>
struct MeshWork<NoFft, Executor>
{
};
}  // namespace detail::evaluation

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
    using Interface = detail::evaluation::KernelInterface<Real, Executor, Interpolation>;
    using G         = detail::evaluation::Geometry<Real, Executor, Interpolation>;
    using Mesh      = detail::evaluation::Mesh<Backend, Executor>;
    struct State
    {
        G                                       geometry;
        std::vector<std::unique_ptr<Interface>> kernels;
        State(PeriodicCell<Real>                                        cell,
              EwaldCutoffs<Real>                                        cutoffs,
              GridShape                                                 grid,
              Interpolation                                             interpolation,
              bool                                                      mesh,
              const auto&                                               prototypes,
              const Executor&                                           e,
              std::shared_ptr<const detail::MeshWindow<Real, Executor>> window = {})
            : geometry(cell,
                       cutoffs,
                       grid,
                       interpolation,
                       mesh,
                       cutoffs.boundary,
                       e,
                       std::move(window))
        {
            for (const auto& kernel : prototypes)
                kernels.push_back(kernel->prepare(geometry, mesh, e));
            geometry.release_host();
        }
        void validate(const Executor& e) const
        {
            geometry.validate(e);
            for (const auto& k : kernels) k->validate(e);
        }
    };
    EwaldCutoffs<Real>                            cutoffs_;
    GridShape                                     grid_{};
    Interpolation                                 interpolation_;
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
            offsets_.push_back(components);
            const auto count = kernel.implementation_->result_components();
            if (count > SIZE_MAX - components)
                throw std::length_error("Combined output size overflows size_t");
            components += count;
            prototypes_.push_back(kernel.implementation_);
        }
        return components;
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
        std::shared_ptr<const State>                                        state;
        std::shared_ptr<const Mesh>                                         mesh;
        std::vector<std::unique_ptr<detail::evaluation::Scratch<Executor>>> scratch;
        std::unique_ptr<detail::evaluation::MeshWork<Backend, Executor>>    fft;
        bool                                                                spectrum_ready = false;
        Workspace(const PreparedPlan& p, const Executor& e) : state(p.state_), mesh(p.mesh_)
        {
            state->validate(e);
            if constexpr (!std::same_as<Backend, NoFft>)
                if (mesh)
                {
                    mesh->validate(e);
                    fft =
                        std::make_unique<detail::evaluation::MeshWork<Backend, Executor>>(*mesh, e);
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
    /// @brief Prepare direct Ewald for a runtime-sized kernel list.
    PreparedPlan(PeriodicCell<Real>                                             cell,
                 EwaldCutoffs<Real>                                             cutoffs,
                 const std::vector<FieldKernel<Real, Executor, Interpolation>>& kernels,
                 const Executor&                                                e)
        : cutoffs_(cutoffs)
    {
        prepare_kernels(kernels);
        state_ =
            std::make_shared<State>(cell, cutoffs_, grid_, interpolation_, false, prototypes_, e);
    }
    /// @brief Prepare PME; interpolation and FFT backend remain replaceable policies.
    PreparedPlan(PeriodicCell<Real>                                             cell,
                 ParticleMeshParameters<Real>                                   parameters,
                 const std::vector<FieldKernel<Real, Executor, Interpolation>>& kernels,
                 Backend                                                        backend,
                 Interpolation                                                  interpolation,
                 const Executor&                                                e)
        requires(!std::same_as<Backend, NoFft>)
        : cutoffs_{parameters.real_space_cutoff,
                   parameters.reciprocal_space_cutoff,
                   parameters.boundary},
          grid_(parameters.grid),
          interpolation_(std::move(interpolation))
    {
        const auto  results = prepare_kernels(kernels);
        std::size_t sources = 1;
        for (auto n : kernels.front().source_shape())
        {
            if (!n || sources > SIZE_MAX / n)
                throw std::length_error("Source tensor size overflows");
            sources *= n;
        }
        state_ =
            std::make_shared<State>(cell, cutoffs_, grid_, interpolation_, true, prototypes_, e);
        mesh_ = std::make_shared<Mesh>(grid_, sources, results, std::move(backend), e);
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
        return {buffer.view(), cell(), grid_, mesh_->forward.batch_size()};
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
        state_->kernels[0]->scatter(state_->geometry, positions, sources, input.view(), e);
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
        state_->validate(e);
        if constexpr (!std::same_as<Backend, NoFft>)
            if (mesh_) mesh_->validate(e);
        e.synchronize();
        auto state = std::make_shared<State>(cell,
                                             cutoffs_,
                                             grid_,
                                             interpolation_,
                                             bool(mesh_),
                                             prototypes_,
                                             e,
                                             state_->geometry.window);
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
        state_->validate(e);
        if constexpr (!std::same_as<Backend, NoFft>)
            if (mesh_) mesh_->validate(e);
        e.synchronize();
        auto state = std::make_shared<State>(cell,
                                             cutoffs_,
                                             grid_,
                                             interpolation_,
                                             bool(mesh_),
                                             prototypes_,
                                             e,
                                             state_->geometry.window);
        std::vector<std::unique_ptr<detail::evaluation::Scratch<Executor>>> scratch;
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
        if (stage > EwaldStage::boundary || write > WriteMode::add)
            throw std::invalid_argument("Invalid evaluation stage or write mode");
        (void)positions.template as<3>();
        if (positions.size() != sources.size() || outputs.size() != field_count())
            throw std::invalid_argument("Field counts do not match the plan");
        if (!std::ranges::equal(sources.shape(), state_->kernels[0]->source_shape()))
            throw std::invalid_argument("Source tensor shape does not match the plan");
        if (work.state != state_ || work.mesh != mesh_)
            throw std::invalid_argument("Workspace belongs to another plan or an earlier cell");
        if ((stage == EwaldStage::complete || stage == EwaldStage::real_space) &&
            std::visit([](const auto& n) { return n.particle_count(); }, neighbors) !=
                positions.size())
            throw std::invalid_argument("Neighbor-list particle count does not match");
        for (std::size_t i = 0; i < field_count(); ++i)
        {
            const auto& k = *state_->kernels[i];
            if (outputs[i].field.size() != positions.size() ||
                !std::ranges::equal(outputs[i].field.shape(), k.result_shape()))
                throw std::invalid_argument("Output tensor shape does not match the kernel");
            if (stage == EwaldStage::complete || stage == EwaldStage::zero_mode ||
                stage == EwaldStage::boundary)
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
                            offsets_[i] * grid_.point_count(),
                            state_->kernels[i]->result_components() * grid_.point_count());
                    };
                    state_->kernels[0]->scatter(g, positions, sources, input.view(), e);
                    mesh_->forward.execute(input, work.fft->fft_scratch(), e);
                    work.spectrum_ready = true;
                    for (std::size_t i = 0; i < field_count(); ++i)
                        state_->kernels[i]->modes(g, input.view(), slice(i), e);
                    mesh_->backward.execute(output, work.fft->fft_scratch(), e);
                    for (std::size_t i = 0; i < field_count(); ++i)
                        state_->kernels[i]->gather(
                            g, positions, outputs[i].field, slice(i), write, e);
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
                if (state_->geometry.boundary.condition == BoundaryCondition::slab)
                    local(EwaldStage::boundary, WriteMode::add);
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
