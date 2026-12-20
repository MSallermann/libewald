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
