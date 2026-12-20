#pragma once
/** @file ewald/evaluation/plan.hpp
 * @brief Runtime-sized field evaluation with shared reciprocal work.
 */
#include <functional>
#include <initializer_list>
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
    FftTransform transform() const
    {
        if constexpr (requires { forward.transform(); })
            return forward.transform();
        else
            return FftTransform::complex;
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
        std::vector<Real>                       source_map_signature;
        State(PeriodicCell<Real>                                        cell,
              EwaldCutoffs<Real>                                        cutoffs,
              GridShape                                                 grid,
              Interpolation                                             interpolation,
              bool                                                      mesh,
              const auto&                                               prototypes,
              const Executor&                                           e,
              std::shared_ptr<const detail::MeshWindow<Real, Executor>> window = {},
              FftTransform        transform       = FftTransform::complex,
              bool                factored        = false,
              bool                expansion       = false,
              MeshDifferentiation differentiation = MeshDifferentiation::spectral)
            : geometry(cell,
                       cutoffs,
                       grid,
                       interpolation,
                       mesh,
                       e,
                       std::move(window),
                       transform,
                       differentiation)
        {
            for (const auto& kernel : prototypes)
                kernels.push_back(factored ? kernel->prepare_factored(geometry, expansion, e)
                                           : kernel->prepare(geometry, mesh, e));
            if (differentiation == MeshDifferentiation::mesh_weights)
                source_map_signature = prototypes.front()->mesh_map_signature(true);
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
    /** @brief Bound PME plans sharing one inverse transform and gather.
     * Bindings retain cell-specific plan states. Rebind after updating any cell.
     * Source shapes may differ; output layouts, cell, grid and interpolation must
     * match. Calls on a workspace must be ordered on the same executor/stream.
     */
    class ReciprocalAccumulator
    {
        friend class PreparedPlan;
        using Memory = detail::ExecutionMemory<Executor>;
        struct Binding
        {
            std::vector<std::shared_ptr<const State>> states;
            std::vector<std::shared_ptr<const State>> potentials;
            std::shared_ptr<Mesh>                     mesh;
            std::vector<std::size_t>                  offsets;
        };
        std::shared_ptr<const Binding> binding_;
        explicit ReciprocalAccumulator(std::shared_ptr<const Binding> binding)
            : binding_(std::move(binding))
        {
        }

       public:
        /** @brief Independent accumulation buffer; clear before each evaluation. */
        class Workspace
        {
            friend class ReciprocalAccumulator;
            friend class PreparedPlan;
            std::shared_ptr<const Binding>              binding;
            typename Backend::buffer_type               spectrum;
            typename Backend::buffer_type               potential, temporary;
            typename Memory::template Buffer<std::byte> scratch;
            bool                                        accumulating = false;
            Workspace(std::shared_ptr<const Binding> b, const Executor& e)
                : binding(std::move(b)),
                  spectrum(binding->mesh->backend.make_buffer(
                      binding->mesh->backward.required_buffer_size(), e)),
                  potential(binding->mesh->backend.make_buffer(
                      binding->potentials.empty()
                          ? 0
                          : binding->offsets.size() *
                                binding->states.front()->geometry.spectral_points(),
                      e)),
                  temporary(binding->mesh->backend.make_buffer(potential.size(), e)),
                  scratch(Memory::template allocate<std::byte>(
                      binding->mesh->backward.workspace_size(), e))
            {
            }
            void validate(const Executor& e) const
            {
                binding->mesh->validate(e);
                spectrum.validate(e);
                if (!binding->potentials.empty())
                {
                    potential.validate(e);
                    temporary.validate(e);
                }
                Memory::validate(scratch, e);
            }

           public:
            Workspace(Workspace&&)                 = default;
            Workspace& operator=(Workspace&&)      = default;
            Workspace(const Workspace&)            = delete;
            Workspace& operator=(const Workspace&) = delete;
        };
        /// @brief Allocate one shared output grid and inverse-transform scratch.
        Workspace make_workspace(const Executor& e) const { return Workspace(binding_, e); }
        /// @brief Start a new sum, including an empty sum if no sources are added.
        void clear(Workspace& work, const Executor& e) const
        {
            if (work.binding != binding_)
                throw std::invalid_argument("Accumulator workspace mismatch");
            work.validate(e);
            auto& target = binding_->potentials.empty() ? work.spectrum : work.potential;
            e.for_each(target.size(),
                       detail::AccumulateMeshSpectrum<Real, true>{target.view(), {nullptr, 0}});
            work.accumulating = true;
        }
        /** @brief Inverse-transform the sum once and gather to target positions.
         * Contexts are unused. This consumes the accumulated spectrum; clear before
         * adding more sources or evaluating again. All output shapes are checked
         * before the inverse transform or any output write.
         */
        void evaluate_into(const FieldView<const Real>&       positions,
                           std::span<const FieldOutput<Real>> outputs,
                           Workspace&                         work,
                           const Executor&                    e,
                           WriteMode                          write = WriteMode::overwrite) const
        {
            if (work.binding != binding_ || !work.accumulating)
                throw std::invalid_argument("Accumulator must be cleared before evaluation");
            if (write > WriteMode::add) throw std::invalid_argument("Invalid write mode");
            (void)positions.template as<3>();
            const auto& state = *binding_->states.front();
            if (outputs.size() != state.kernels.size())
                throw std::invalid_argument("Accumulator output count mismatch");
            for (std::size_t i = 0; i < outputs.size(); ++i)
                if (outputs[i].field.size() != positions.size() ||
                    !std::ranges::equal(outputs[i].field.shape(), state.kernels[i]->result_shape()))
                    throw std::invalid_argument("Accumulator output shape mismatch");
            work.validate(e);
            state.validate(e);
            if (!binding_->potentials.empty())
            {
                const auto& potential = *binding_->potentials.front();
                potential.validate(e);
                const auto points = state.geometry.spectral_points();
                for (std::size_t i = 0; i < outputs.size(); ++i)
                    potential.kernels[i]->expand_potential(
                        potential.geometry,
                        work.potential.view().subview(i * points, points),
                        work.spectrum.view().subview(
                            binding_->offsets[i] * points,
                            state.kernels[i]->result_components() * points),
                        e);
            }
            work.accumulating = false;
            binding_->mesh->backward.execute(
                work.spectrum, {work.scratch.data(), work.scratch.size()}, e);
            const auto points = state.geometry.spectral_points();
            for (std::size_t i = 0; i < outputs.size(); ++i)
                state.kernels[i]->gather(state.geometry,
                                         positions,
                                         outputs[i].field,
                                         SpatialView<Real>(work.spectrum.view().data() +
                                                               2 * binding_->offsets[i] * points,
                                                           state.geometry.grid,
                                                           state.kernels[i]->result_components(),
                                                           state.geometry.transform),
                                         write,
                                         e);
        }
    };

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
            binding->potentials.push_back(std::make_shared<State>(p.cell(),
                                                                  p.cutoffs_,
                                                                  p.grid_,
                                                                  p.interpolation_,
                                                                  true,
                                                                  p.prototypes_,
                                                                  e,
                                                                  p.state_->geometry.window,
                                                                  p.mesh_->transform(),
                                                                  true,
                                                                  binding->potentials.empty()));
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
                       detail::CopyMeshSpectrum<Real>{input, spectrum.coefficients});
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
                       detail::AccumulateMeshSpectrum<Real, false>{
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
        e.for_each(
            output.size(),
            detail::AccumulateMeshSpectrum<Real, false>{sum.spectrum.view(), output.view(), scale});
    }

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
        : cutoffs_{parameters.real_space_cutoff, parameters.reciprocal_space_cutoff},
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
        state_  = std::make_shared<State>(cell,
                                          cutoffs_,
                                          grid_,
                                          interpolation_,
                                          true,
                                          prototypes_,
                                          e,
                                          nullptr,
                                          mesh_->transform(),
                                          false,
                                          false,
                                          differentiation_);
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
                                             state_->geometry.window,
                                             state_->geometry.transform,
                                             false,
                                             false,
                                             differentiation_);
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
                                             state_->geometry.window,
                                             state_->geometry.transform,
                                             false,
                                             false,
                                             differentiation_);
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
        if (stage > EwaldStage::zero_mode || write > WriteMode::add)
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
