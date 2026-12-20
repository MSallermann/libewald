#pragma once

/** @file detail/mesh/tasks.hpp
 * @brief Internal mesh tasks used by the prepared evaluator.
 *
 * Memory placement and scatter races are handled by the selected executor.
 * This is not an application-facing mesh API.
 */
#include <libewald/detail/mesh/prepared_operator.hpp>
#include <libewald/ewald/mesh/fft.hpp>
#include <libewald/ewald/mesh/interpolation.hpp>
#include <libewald/ewald/summation/reciprocal_space.hpp>
#include <libewald/execution/memory.hpp>

namespace libewald::detail
{
/** @brief Clear or accumulate component-major reciprocal coefficients. */
template <class Real, bool Clear>
struct AccumulateMeshSpectrum
{
    ComplexView<Real>         destination, source;
    Real                      scale = Real{1};
    LIBEWALD_HOST_DEVICE void operator()(std::size_t i) const
    {
        if constexpr (Clear)
        {
            destination.real(i)      = Real{0};
            destination.imaginary(i) = Real{0};
        }
        else
        {
            destination.real(i) += scale * source.real(i);
            destination.imaginary(i) += scale * source.imaginary(i);
        }
    }
};
/// @brief Copy retained Fourier coefficients in the executor's memory space.
template <class Real>
struct CopyMeshSpectrum
{
    ComplexView<Real>         destination;
    ComplexView<const Real>   source;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t i) const
    {
        destination.real(i)      = source.real(i);
        destination.imaginary(i) = source.imaginary(i);
    }
};

template <class Interpolation, class Positions, class Sources, class Executor>
struct ScatterParticles
{
    using Real = typename Interpolation::scalar_type;
    typename ExecutionMemory<Executor>::template Capture<Interpolation> interpolation;
    PeriodicCell<Real>                                                  cell;
    GridShape                                                           shape;
    std::size_t                                                         points;
    Positions                                                           positions;
    Sources                                                             sources;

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
    typename ExecutionMemory<Executor>::template Capture<Interpolation> interpolation;
    PeriodicCell<Real>                                                  cell;
    GridShape                                                           shape;
    std::size_t                                                         points;
    Positions                                                           positions;
    Results                                                             results;
    Mesh                                                                mesh;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t particle) const
    {
        gather_particle<Add>(
            interpolation, cell, shape, points, positions[particle], mesh, results[particle]);
    }
};

// Adjacent lanes read adjacent stencil points, then reduce the particle's
// component vector. This avoids assigning a whole high-rank gather to one
// thread, without introducing shared scratch or changing interpolation weights.
template <class Interpolation, class Positions, class Results, class Mesh, class Result, bool Add>
struct GatherStencilSum
{
    using Real       = typename Interpolation::scalar_type;
    using value_type = Result;
    Interpolation                interpolation;
    PeriodicCell<Real>           cell;
    GridShape                    shape;
    Positions                    positions;
    Results                      results;
    Mesh                         mesh;
    static constexpr std::size_t partitions = 32;

    LIBEWALD_HOST_DEVICE void accumulate(std::size_t particle,
                                         std::size_t part,
                                         Result&     value) const
    {
        if constexpr (requires {
                          requires std::same_as<Interpolation,
                                                typename Interpolation::dispatched_interpolation>;
                      })
            interpolation.visit([&](const auto& fixed)
                                { accumulate_fixed(fixed, particle, part, value); });
        else
            accumulate_fixed(interpolation, particle, part, value);
    }
    template <class Fixed>
    LIBEWALD_HOST_DEVICE void accumulate_fixed(const Fixed& fixed,
                                               std::size_t  particle,
                                               std::size_t  part,
                                               Result&      value) const
    {
        constexpr auto order   = Fixed::order;
        const auto     stencil = fixed.stencil(cell, shape, positions[particle]);
        const auto     points  = shape.x * shape.y * shape.z;
        for (std::size_t i = part; i < order * order * order; i += partitions)
        {
            const auto x     = i / (order * order);
            const auto y     = (i / order) % order;
            const auto z     = i % order;
            const auto point = (stencil.indices[0][x] * shape.y + stencil.indices[1][y]) * shape.z +
                               stencil.indices[2][z];
            const Real weight =
                stencil.weights[0][x] * stencil.weights[1][y] * stencil.weights[2][z];
            for (std::size_t c = 0; c < Result::size; ++c)
                value.data()[c] += weight * mesh.real(c * points + point);
        }
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t particle, const Result& value) const
    {
        auto       output  = results[particle];
        const auto offsets = logical_offsets<0, Result::rank>(output);
        for (std::size_t c = 0; c < Result::size; ++c)
            if constexpr (Add)
                output.data()[offsets[c]] += value.data()[c];
            else
                output.data()[offsets[c]] = value.data()[c];
    }
};

// Select only policies that explicitly identify themselves as supported
// B-spline implementations. Derived or custom policies retain their own gather
// semantics. Views are passed by value so device tasks own their view metadata.
template <class Result,
          bool Add,
          class Interpolation,
          class Positions,
          class Results,
          class Mesh,
          class Executor>
void submit_device_gather(const Interpolation&                                     interpolation,
                          const PeriodicCell<typename Interpolation::scalar_type>& cell,
                          GridShape                                                shape,
                          Positions                                                positions,
                          Results                                                  results,
                          Mesh                                                     mesh,
                          const Executor&                                          executor)
{
    if constexpr (SumExecutionPolicy<Executor> &&
                  (requires {
                       requires std::same_as<Interpolation,
                                            typename Interpolation::separable_interpolation>;
                   } ||
                   requires {
                       requires std::same_as<Interpolation,
                                            typename Interpolation::dispatched_interpolation>;
                   }))
    {
        using Task = GatherStencilSum<Interpolation, Positions, Results, Mesh, Result, Add>;
        executor.reduce_sum(positions.size(),
                            Task::partitions,
                            Task{interpolation, cell, shape, positions, results, mesh});
    }
    else
        executor.for_each(
            positions.size(),
            GatherParticles<Interpolation, Positions, Results, Mesh, Executor, Add>{
                interpolation, cell, shape, shape.point_count(), positions, results, mesh});
}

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
    typename ExecutionMemory<Executor>::template Capture<Kernel> kernel;
    const prepared_reciprocal_operator_t<Kernel>*                operators;
    std::size_t                                                  offset;
    Tail                                                         tail;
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
        if (scale != Real{0}) mode = operators[point].apply(real, imaginary);
        for (std::size_t c = 0; c < Result::size; ++c)
        {
            output.real((offset + c) * points + point)      = scale * mode.real.data()[c];
            output.imaginary((offset + c) * points + point) = scale * mode.imaginary.data()[c];
        }
        tail.apply(point, points, scale, real, imaginary, output);
    }
};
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

}  // namespace libewald::detail
