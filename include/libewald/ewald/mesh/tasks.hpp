#pragma once

/** @file ewald/mesh/tasks.hpp
 * @brief Shared mesh tasks; memory placement and scatter races are handled by executors.
 */
#include <libewald/detail/execution_storage.hpp>
#include <libewald/ewald/mesh/interpolation.hpp>
#include <libewald/ewald/mesh/plan.hpp>

namespace libewald::detail
{
template <class Interpolation, class Positions, class Sources, class Executor>
struct ScatterParticles
{
    using Real = typename Interpolation::scalar_type;
    typename ExecutionStorage<Executor>::template Capture<Interpolation> interpolation;
    PeriodicCell<Real>                                                   cell;
    GridShape                                                            shape;
    std::size_t                                                          points;
    Positions                                                            positions;
    Sources                                                              sources;

    template <class Mesh, class Add>
    LIBEWALD_HOST_DEVICE void operator()(std::size_t particle, Mesh mesh, Add add) const
    {
        scatter_particle(
            interpolation, cell, shape, points, positions[particle], sources[particle], mesh, add);
    }
};

template <class Interpolation,
          class Positions,
          class Results,
          class Mesh,
          class Executor,
          bool Add = false>
struct GatherParticles
{
    using Real = typename Interpolation::scalar_type;
    typename ExecutionStorage<Executor>::template Capture<Interpolation> interpolation;
    PeriodicCell<Real>                                                   cell;
    GridShape                                                            shape;
    std::size_t                                                          points;
    Positions                                                            positions;
    Results                                                              results;
    Mesh                                                                 mesh;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t particle) const
    {
        gather_particle<Add>(
            interpolation, cell, shape, points, positions[particle], mesh, results[particle]);
    }
};

// A recursive aggregate keeps channel captures trivially copyable on CUDA.
// std::tuple remains useful on the host for owning plans and selecting channels.
struct EndModeChannels
{
    template <class... Args>
    LIBEWALD_HOST_DEVICE void apply(const Args&...) const
    {
    }
};
template <class Kernel, class Executor, class Tail>
struct ModeChannels
{
    using Real = kernel_scalar_t<Kernel>;
    typename ExecutionStorage<Executor>::template Capture<Kernel> kernel;
    const typename Kernel::reciprocal_space_operator_type*        operators;
    std::size_t                                                   offset;
    Tail                                                          tail;
    template <class Source, class Mesh>
    LIBEWALD_HOST_DEVICE void apply(std::size_t   point,
                                    std::size_t   points,
                                    Real          scale,
                                    const Source& real,
                                    const Source& imaginary,
                                    Mesh          output) const
    {
        using Result = typename Kernel::result_type;
        SplitComplexOperator<Result> mode{};
        if (scale != Real{0})
            mode = apply_reciprocal_operator(kernel, operators[point], real, imaginary);
        for (std::size_t c = 0; c < Result::size; ++c)
        {
            output.real((offset + c) * points + point)      = scale * mode.real.data()[c];
            output.imaginary((offset + c) * points + point) = scale * mode.imaginary.data()[c];
        }
        tail.apply(point, points, scale, real, imaginary, output);
    }
};
template <std::size_t I = 0, class Plan>
auto mode_channels(const Plan& plan)
{
    if constexpr (I == Plan::channel_count)
        return EndModeChannels{};
    else
    {
        using Kernel = std::remove_cvref_t<decltype(plan.template channel_kernel<I>())>;
        auto tail    = mode_channels<I + 1>(plan);
        return ModeChannels<Kernel, typename Plan::executor_type, decltype(tail)>{
            plan.template channel_kernel<I>(),
            plan.template operator_data<I>(),
            Plan::template result_component_offset<I>(),
            tail};
    }
}

template <class Source, class Channels, class SourceMesh, class ResultMesh>
struct ApplyMeshModes
{
    using Real = typename Source::value_type;
    std::size_t               points;
    const Real*               corrections;
    Real                      inverse_volume;
    Channels                  channels;
    SourceMesh                input;
    ResultMesh                output;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t point) const
    {
        Source     real{}, imaginary{};
        const Real scale = inverse_volume * corrections[point];
        if (scale != Real{0})
            for (std::size_t c = 0; c < Source::size; ++c)
            {
                real.data()[c]      = input.real(c * points + point);
                imaginary.data()[c] = input.imaginary(c * points + point);
            }
        // Every mode is written, including k=0 and modes outside the cutoff.
        channels.apply(point, points, scale, real, imaginary, output);
    }
};

// The caller validates every field and all storage before entering this pipeline.
// One assignment and forward FFT feed every channel; one batched inverse follows.
template <class Plan,
          class Positions,
          class Sources,
          class Results,
          class Workspace,
          class Executor>
void mesh_reciprocal(const Plan&      plan,
                     const Positions& positions,
                     const Sources&   sources,
                     Results          results,
                     Workspace&       workspace,
                     const Executor&  executor)
{
    const auto p        = borrow_field(positions);
    const auto s        = borrow_field(sources);
    using Interpolation = std::remove_cvref_t<decltype(plan.interpolation())>;
    auto& input         = workspace.source_grid();
    auto& output        = workspace.result_grid();
    ExecutionStorage<Executor>::scatter(
        positions.size(),
        ScatterParticles<Interpolation, decltype(p), decltype(s), Executor>{
            plan.interpolation(), plan.cell(), plan.parameters().grid, plan.point_count(), p, s},
        input.view(),
        executor);
    if (positions.empty()) return;
    plan.forward_plan().execute(input, workspace.fft_scratch(), executor);
    const auto channels = mode_channels(plan);
    using Source        = typename Plan::source_type;
    executor.for_each(
        plan.point_count(),
        ApplyMeshModes<Source, decltype(channels), decltype(input.view()), decltype(output.view())>{
            plan.point_count(),
            plan.correction_data(),
            typename Plan::scalar_type{1} / plan.cell().volume(),
            channels,
            input.view(),
            output.view()});
    plan.backward_plan().execute(output, workspace.fft_scratch(), executor);
    [&]<std::size_t... I>(std::index_sequence<I...>)
    {
        (
            [&]
            {
                auto result     = std::get<I>(results);
                using Kernel    = std::remove_cvref_t<decltype(plan.template channel_kernel<I>())>;
                const auto view = output.view().subview(
                    Plan::template result_component_offset<I>() * plan.point_count(),
                    Kernel::result_type::size * plan.point_count());
                executor.for_each(positions.size(),
                                  GatherParticles<Interpolation,
                                                  decltype(p),
                                                  decltype(result),
                                                  decltype(view),
                                                  Executor>{plan.interpolation(),
                                                            plan.cell(),
                                                            plan.parameters().grid,
                                                            plan.point_count(),
                                                            p,
                                                            result,
                                                            view});
            }(),
            ...);
    }(std::make_index_sequence<Plan::channel_count>{});
}
}  // namespace libewald::detail
