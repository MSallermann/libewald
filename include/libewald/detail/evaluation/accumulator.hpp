#pragma once
/** @file detail/evaluation/accumulator.hpp
 * @brief Bound reciprocal sums and their independent mutable workspaces.
 */
#include <libewald/detail/evaluation/mesh.hpp>
#include <libewald/detail/evaluation/state.hpp>
namespace libewald
{
template <std::floating_point Real,
          SumExecutionPolicy  Executor,
          class Backend,
          MeshInterpolation Interpolation>
class PreparedPlan;
}
namespace libewald::detail::evaluation
{
template <class Real, class Executor, class Backend, class Interpolation>
class ReciprocalAccumulator
{
    using State = PreparedState<Real, Executor, Interpolation>;
    using Mesh  = evaluation::Mesh<Backend, Executor>;

    friend class libewald::PreparedPlan<Real, Executor, Backend, Interpolation>;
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
        friend class libewald::PreparedPlan<Real, Executor, Backend, Interpolation>;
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
              scratch(
                  Memory::template allocate<std::byte>(binding->mesh->backward.workspace_size(), e))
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
        if (work.binding != binding_) throw std::invalid_argument("Accumulator workspace mismatch");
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
                    work.spectrum.view().subview(binding_->offsets[i] * points,
                                                 state.kernels[i]->result_components() * points),
                    e);
        }
        work.accumulating = false;
        binding_->mesh->backward.execute(
            work.spectrum, {work.scratch.data(), work.scratch.size()}, e);
        const auto points = state.geometry.spectral_points();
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
}  // namespace libewald::detail::evaluation
