#pragma once
/** @file ewald/evaluation/accumulator.hpp
 * @brief Combine reciprocal contributions from prepared PME plans before one inverse FFT.
 *
 * PreparedPlan binds compatible source plans and adds their contributions; this
 * file owns the shared binding, mutable sum, and final inverse transform/gather.
 * The application-facing type is PreparedPlan::ReciprocalAccumulator.
 */
#include <libewald/ewald/evaluation/mesh.hpp>
#include <libewald/ewald/evaluation/state.hpp>
namespace libewald
{
template <std::floating_point Real,
          SumExecutionPolicy  Executor,
          class Backend,
          MeshInterpolation Interpolation>
class PreparedPlan;
}
namespace libewald::evaluation
{
/** @brief Sum compatible reciprocal fields in Fourier space, then gather their sum.
 *
 * For output field f, mesh channel c, and stored Fourier mode k, ordinary
 * accumulation computes
 * @code
 * S[f,c,k] = sum_a scale[a] * U[a,f,c,k]
 * y[f](x_i) = Gather_f(inverse_FFT(S[f]), x_i).
 * @endcode
 * Here a labels accumulation calls (a plan may contribute more than once), and
 * U is that call's reciprocal field spectrum after applying its source plan's
 * kernel operator. Each plan retains its own source representation, splitting
 * parameter, and cutoff. Channels are output components for spectral
 * differentiation, or intermediate mesh channels for mesh differentiation;
 * Gather_f includes the selected interpolation and differentiation policy.
 * All fields/channels share one batched inverse FFT invocation.
 *
 * A factored accumulator instead sums one scalar potential per field, then
 * applies a common expansion E to obtain the output channels:
 * @code
 * P[f,k] = sum_a scale[a] * Phi[a,f,k]
 * S[f,c,k] = E[f,c,k] * P[f,k].
 * @endcode
 * This postpones channel expansion until all sources have contributed. With
 * mesh differentiation, the channels are already compact and the factored
 * factory returns an ordinary accumulator.
 *
 * Create this object through a prepared plan's make_reciprocal_accumulator()
 * or make_factored_reciprocal_accumulator(). Those factories check compatible
 * cells, grids, transform layouts, interpolation, and output semantics. The
 * binding retains the cell-specific prepared states; create a new accumulator
 * after updating a contributing plan's cell.
 *
 * Contributions are submitted through the bound source plans, not this object:
 * @code
 * auto sum = dipole_plan.make_reciprocal_accumulator({std::cref(quadrupole_plan)});
 * auto work = sum.make_workspace(executor);
 * sum.clear(work, executor);
 * dipole_plan.accumulate_reciprocal(dipole_positions, dipoles, dipole_work,
 *                                  work, executor);
 * quadrupole_plan.accumulate_reciprocal(quadrupole_positions, quadrupoles,
 *                                      quadrupole_work, work, executor, scale);
 * sum.evaluate_into(target_positions, outputs, work, executor);
 * @endcode
 * accumulate_reciprocal_from_spectrum() can instead reuse a retained source FFT.
 * Only the reciprocal contribution is produced: real-space, self, and boundary
 * terms must be evaluated separately. Each mutable workspace requires ordered
 * calls on the same executor/stream and must outlive queued work.
 */
template <class Real, class Executor, class Backend, class Interpolation>
class ReciprocalAccumulator
{
    using State = PreparedState<Real, Executor, Interpolation>;
    using Mesh  = evaluation::Mesh<Backend, Executor>;

    friend class libewald::PreparedPlan<Real, Executor, Backend, Interpolation>;
    using Memory = libewald::execution::Memory<Executor>;
    /** @brief Shared preparation retained by the accumulator and its workspaces.
     * states identifies the source plans allowed to contribute. potentials is
     * empty for ordinary accumulation; otherwise it has one factored preparation
     * per state, in the same order. Only potentials.front() prepares the common
     * channel expansion used during evaluate_into().
     */
    struct Binding
    {
        std::vector<std::shared_ptr<const State>> states;
        std::vector<std::shared_ptr<const State>> potentials;
        // Reuse the creating plan's FFT plans; mutable buffers belong to Workspace.
        std::shared_ptr<Mesh> mesh;
        // offsets[f] is the first mesh channel of field f, not a byte offset.
        // For N stored modes, channel c begins at (offsets[f] + c) * N
        // complex coefficients in the combined spectrum.
        std::vector<std::size_t> offsets;
    };
    std::shared_ptr<const Binding> binding_;
    explicit ReciprocalAccumulator(std::shared_ptr<const Binding> binding)
        : binding_(std::move(binding))
    {
    }

   public:
    /** @brief Move-only storage for one clear/add/evaluate cycle at a time.
     *
     * Allocation does not start a sum. clear() zeros the accumulation buffer and
     * permits zero or more additions from bound plans; evaluate_into() consumes
     * that sum. Call clear() again before adding or evaluating another sum.
     * clear() can also discard an unfinished sum. Separate workspaces share
     * preparation but never their mutable buffers, and cannot be exchanged
     * between independently created accumulator bindings.
     *
     * Buffers live in the executor's memory space. Moving transfers ownership;
     * finish outstanding uses before destroying a workspace or replacing its
     * storage through move assignment.
     */
    class Workspace
    {
        friend class ReciprocalAccumulator;
        friend class libewald::PreparedPlan<Real, Executor, Backend, Interpolation>;
        std::shared_ptr<const Binding> binding;
        // Ordinary mode accumulates S here. Factored mode writes E * P here
        // just before the in-place inverse FFT replaces spectra with mesh data.
        typename Backend::buffer_type spectrum;
        // Factored mode only: P and one source contribution Phi, respectively.
        // Each has one N-mode complex spectrum per output field, not per channel.
        typename Backend::buffer_type potential, temporary;
        // Backend-required inverse FFT scratch; independent of source workspaces.
        typename Memory::template Buffer<std::byte> scratch;
        // True after clear, false once evaluation starts consuming the spectrum.
        bool accumulating = false;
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
              scratch(
                  Memory::template allocate<std::byte>(binding->mesh->backward.workspace_size(), e))
        {
        }
        // Check FFT plans and buffer placement against the executor before use.
        // This does not synchronize outstanding work or check the sum lifecycle.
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
    /** @brief Allocate independent sum storage using this binding's FFT layout.
     * Includes the combined output grid and inverse-transform scratch, plus
     * scalar-potential sum/scratch buffers for factored accumulation. Source
     * assignment and forward FFTs use the contributing plans' own workspaces.
     * The returned workspace must be cleared before its first addition or gather.
     */
    Workspace make_workspace(const Executor& e) const { return Workspace(binding_, e); }
    /** @brief Set S = 0 (ordinary) or P = 0 (factored) and start a new sum.
     * Discards any previous contributions and enables additions and evaluation.
     * Evaluating immediately gives a zero reciprocal field: overwrite mode writes
     * zeros, while add mode adds zero to the existing outputs.
     *
     * work must belong to this binding and be compatible with e. Clearing is
     * submitted through e; subsequent calls must be ordered after it. Source
     * spectra retained in contributing plans' workspaces are unaffected.
     */
    void clear(Workspace& work, const Executor& e) const
    {
        if (work.binding != binding_) throw std::invalid_argument("Accumulator workspace mismatch");
        work.validate(e);
        auto& target = binding_->potentials.empty() ? work.spectrum : work.potential;
        e.for_each(target.size(),
                   libewald::mesh::AccumulateMeshSpectrum<Real, true>{target.view(), {nullptr, 0}});
        work.accumulating = true;
    }
    /** @brief Compute y[f](x_i) = Gather_f(inverse_FFT(S[f]), x_i).
     * For factored sums, first form S[f,c,k] = E[f,c,k] * P[f,k]. Then execute
     * one batched inverse FFT and gather each field to the supplied targets,
     * which may differ from every contributing source's positions.
     *
     * @param positions Cartesian target positions, with tensor shape {3}.
     * @param outputs One field per bound kernel, in the creating plan's kernel
     * order. Each field must have positions.size() entries and that kernel's
     * result tensor shape. FieldOutput contexts are unused for this reciprocal sum.
     * @param work Workspace cleared by this accumulator, with zero or more source
     * contributions added since then. A previously evaluated sum cannot be reused.
     * @param e Executor compatible with the bound FFT plans and workspace storage.
     * Calls using work must be ordered on the same executor/stream; retain target
     * and output storage until queued work completes.
     * @param write overwrite sets outputs[f](i) = y[f](x_i); add performs
     * outputs[f](i) += y[f](x_i).
     *
     * Binding, lifecycle, write mode, and all output shapes are checked before
     * transforming or writing outputs. Invalid requests throw std::invalid_argument;
     * an output-shape failure leaves the sum available for a corrected call.
     * Once the inverse FFT is submitted, work is marked consumed even if that
     * transform or the gather fails. Call clear() before adding or evaluating again.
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
                    work.spectrum.view().subview(binding_->offsets[i] * points,
                                                 state.kernels[i]->result_components() * points),
                    e);
        }
        // The inverse FFT overwrites the spectrum, so it cannot be gathered again
        // as a reciprocal sum. Consume it before invoking the backend, including
        // when execution throws after partially modifying the buffer.
        work.accumulating = false;
        binding_->mesh->backward.execute(
            work.spectrum, {work.scratch.data(), work.scratch.size()}, e);
        const auto points = state.geometry.spectral_points();
        // FFT buffers store interleaved complex scalars. Each preceding channel
        // therefore occupies 2 * points Real values, also for the padded in-place
        // real-transform layout; SpatialView interprets the spatial storage.
        for (std::size_t i = 0; i < outputs.size(); ++i)
            state.kernels[i]->gather(
                state.geometry,
                positions,
                outputs[i].field,
                SpatialView<Real>(work.spectrum.view().data() + 2 * binding_->offsets[i] * points,
                                  state.geometry.grid,
                                  state.kernels[i]->result_components(),
                                  state.geometry.transform),
                write,
                e);
    }
};
}  // namespace libewald::evaluation
