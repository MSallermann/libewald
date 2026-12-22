#pragma once

/** @file ewald/mesh/tasks.hpp
 * @brief Internal mesh tasks used by the prepared evaluator.
 *
 * Memory placement and scatter races are handled by the selected executor.
 * This is not an application-facing mesh API.
 *
 * Particle tasks perform assignment and interpolation; mode tasks operate on
 * the spectra between the forward and inverse FFTs. Keeping these as small
 * callables lets CPU and CUDA executors schedule the same numerical operations
 * without making interpolation policies or interaction kernels manage threads.
 *
 * Meshes and fields are borrowed views in the executor's memory space. Copying
 * a task copies its view metadata, not the underlying buffers. The caller must
 * validate sizes/layouts and retain buffers and prepared operators until queued
 * work completes; these tasks neither validate ownership nor synchronize.
 */
#include <libewald/ewald/mesh/fft.hpp>
#include <libewald/ewald/mesh/interpolation.hpp>
#include <libewald/ewald/mesh/prepared_operator.hpp>
#include <libewald/ewald/summation/reciprocal_space.hpp>
#include <libewald/execution/memory.hpp>

namespace libewald::mesh
{
/** @brief Clear a reciprocal accumulator or add a scaled spectrum to it.
 * Clear selects the operation at compile time so one callable serves both
 * accumulator initialization and successive source contributions. The task
 * works on stored complex coefficients, whether the FFT layout is full or
 * Hermitian-packed; it does not infer a spatial grid or transform the data.
 * Source and destination must have matching layouts for accumulation. Separate
 * submissions updating the same destination require executor ordering.
 */
template <class Real, bool Clear>
struct AccumulateMeshSpectrum
{
    ComplexView<Real> destination, source;
    Real              scale = Real{1};
    /** @brief Update one flat coefficient, including both its real and imaginary parts.
     * The executor assigns each i to one invocation, so no atomic addition is
     * needed within a submission. Clear never reads source or scale, allowing
     * an empty source view when initializing the accumulator.
     */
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
/** @brief Stage a retained source spectrum into a mutable evaluation workspace.
 * A cached source FFT can be reused by subsequent reciprocal evaluations.
 * Copying in the executor's memory space avoids a host round trip and leaves
 * the retained spectrum untouched when the workspace is reused. Views must
 * have matching coefficient counts/layouts; this is not a layout conversion
 * or an overlap-safe move between shifted ranges.
 */
template <class Real>
struct CopyMeshSpectrum
{
    ComplexView<Real>       destination;
    ComplexView<const Real> source;
    /** @brief Copy one stored complex coefficient without scaling or conjugation.
     * Independent indices can be scheduled in parallel. The caller supplies
     * the coefficient range and orders later consumers after this copy.
     */
    LIBEWALD_HOST_DEVICE void operator()(std::size_t i) const
    {
        destination.real(i)      = source.real(i);
        destination.imaginary(i) = source.imaginary(i);
    }
};

/** @brief Adapt per-particle interpolation to the executor's scatter interface.
 * The interpolation policy supplies the stencil; the executor supplies the
 * mesh and addition policy. That separation permits ordinary or atomic writes
 * without duplicating assignment mathematics in CPU and CUDA implementations.
 * Captures borrow/copy policy state according to the executor's memory rules;
 * points is the logical spatial point count of one component grid, excluding
 * FFT padding. This task does not clear the mesh before assignment.
 */
template <class Interpolation, class Positions, class Sources, class Executor>
struct ScatterParticles
{
    using Real = typename Interpolation::scalar_type;
    typename libewald::execution::Memory<Executor>::template Capture<Interpolation> interpolation;
    PeriodicCell<Real>                                                              cell;
    GridShape                                                                       shape;
    std::size_t                                                                     points;
    Positions                                                                       positions;
    Sources                                                                         sources;

    /** @brief Scatter one particle's source components through their common stencil.
     * Multiple particles may hit the same mesh element, including repeated
     * periodic indices within a stencil. add must implement the write policy
     * appropriate to the executor's scheduling; this wrapper supplies no lock
     * or reduction buffer of its own.
     */
    template <class Mesh, class Add>
    LIBEWALD_HOST_DEVICE void operator()(std::size_t particle, Mesh mesh, Add add) const
    {
        scatter_particle(
            interpolation, cell, shape, points, positions[particle], sources[particle], mesh, add);
    }
};

/** @brief Assign sources using independent component grids when they fill the host workers.
 * Each component range sees particles in their original order, so no atomic
 * writes or per-thread mesh copies are needed. Smaller source tensors and
 * device executors retain particle-parallel assignment.
 */
template <class Interpolation, class Positions, class Sources, class Mesh, class Executor>
void submit_mesh_scatter(const Interpolation&                                     interpolation,
                         const PeriodicCell<typename Interpolation::scalar_type>& cell,
                         GridShape                                                shape,
                         const Positions&                                         positions,
                         const Sources&                                           sources,
                         Mesh                                                     mesh,
                         const Executor&                                          executor)
{
    const auto points = shape.point_count();
    if constexpr (HostExecutionPolicy<Executor> && Sources::tensor_size > 1)
    {
        const auto workers = executor.concurrency();
        if (workers > 1 && Sources::tensor_size >= workers)
        {
            // Aim for at least two ranges per worker, with small component
            // groups to reuse stencils without streaming across the whole mesh.
            const auto block = std::min<std::size_t>(
                8, std::max<std::size_t>(1, Sources::tensor_size / workers / 2));
            executor.for_each(mesh.size(), libewald::execution::ClearMesh<Mesh>{mesh});
            executor.for_each((Sources::tensor_size + block - 1) / block,
                              [&](std::size_t range)
                              {
                                  const auto first = range * block;
                                  const auto count = std::min(block, Sources::tensor_size - first);
                                  for (std::size_t particle = 0; particle < positions.size();
                                       ++particle)
                                      scatter_particle(interpolation,
                                                       cell,
                                                       shape,
                                                       points,
                                                       positions[particle],
                                                       sources[particle],
                                                       mesh,
                                                       libewald::execution::AddMeshValue{},
                                                       first,
                                                       count);
                              });
            return;
        }
    }
    libewald::execution::Algorithms<Executor>::scatter(
        positions.size(),
        ScatterParticles<Interpolation, Positions, Sources, Executor>{
            interpolation, cell, shape, points, positions, sources},
        mesh,
        executor);
}

/** @brief Gather an entire particle result with one executor invocation.
 * This path avoids cross-thread reductions for small outputs and preserves
 * arbitrary interpolation policies that cannot use the B-spline-specific
 * cooperative gather. gather_particle owns the stencil/contraction algorithm,
 * including the shared row-wise path for supported small GPU results.
 * Each invocation owns one output particle, so read-only mesh access needs
 * no atomic writes. Add selects accumulation into, rather than replacement of,
 * the existing particle result.
 */
template <class Interpolation,
          class Positions,
          class Results,
          class Mesh,
          class Executor,
          bool Add = false>
struct GatherParticles
{
    using Real = typename Interpolation::scalar_type;
    typename libewald::execution::Memory<Executor>::template Capture<Interpolation> interpolation;
    PeriodicCell<Real>                                                              cell;
    GridShape                                                                       shape;
    std::size_t                                                                     points;
    Positions                                                                       positions;
    Results                                                                         results;
    Mesh                                                                            mesh;
    /** @brief Interpolate one particle and store it using the field view's strides.
     * Delegation keeps write-mode and custom-policy behavior identical to the
     * ordinary gather entry point instead of reimplementing either here.
     */
    LIBEWALD_HOST_DEVICE void operator()(std::size_t particle) const
    {
        gather_particle<Add>(
            interpolation, cell, shape, points, positions[particle], mesh, results[particle]);
    }
};

/** @brief Cooperatively gather a large result vector through the sum-task interface.
 * A particle is one reduction row; each native-lane partition visits a disjoint
 * subset of its stencil slots. The GPU executor maps these partitions to a
 * warp/wave, allowing adjacent lanes to read neighboring stencil points instead of
 * giving a whole high-rank gather to one thread. Wrapped indices need not be
 * adjacent, but every stencil contribution is still included exactly once.
 *
 * The executor combines partial Result values and calls store once per
 * particle. The task itself owns no mesh-sized scratch and does not change
 * interpolation weights. Its methods expect a supported fixed-order B-spline
 * policy, or the runtime policy that dispatches to those fixed-order policies.
 */
template <class Interpolation,
          class Positions,
          class Results,
          class Mesh,
          class Result,
          bool        Add,
          std::size_t Partitions>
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
    static constexpr std::size_t partitions = Partitions;  ///< One partition per native lane.

    /** @brief Add one partition's contribution using the selected spline order.
     * Runtime order dispatch is confined to the interpolation task, avoiding
     * separate instantiations of an entire prepared PME evaluator for every
     * order. value is the executor's partial sum, not a particle output buffer;
     * it is accumulated into rather than cleared here.
     */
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
    /** @brief Traverse stencil slots part, part+partitions, ... and add all output components.
     * The tensor-product weight is computed once per slot and reused across
     * component-major mesh grids. Partitioning slots rather than wrapped mesh
     * indices preserves repeated contributions on grids smaller than a stencil.
     * part must be below partitions, and the executor initializes partial sums
     * to the additive identity before starting the reduction.
     */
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
    /** @brief Write the reduced vector once, respecting output strides and Add.
     * Reduction uses a contiguous temporary Result; libewald::detail::logical_offsets maps that
     * vector back into the caller's possibly strided tensor view. Deferring
     * this write until reduction completes avoids inter-partition output races.
     */
    LIBEWALD_HOST_DEVICE void store(std::size_t particle, const Result& value) const
    {
        auto       output  = results[particle];
        const auto offsets = libewald::detail::logical_offsets<0, Result::rank>(output);
        for (std::size_t c = 0; c < Result::size; ++c)
            if constexpr (Add)
                output.data()[offsets[c]] += value.data()[c];
            else
                output.data()[offsets[c]] = value.data()[c];
    }
};

/** @brief Submit either a per-particle or cooperative device gather.
 * Supported B-spline policies with more than four result components use the
 * cooperative path when the executor provides sum reductions. Smaller outputs
 * use one invocation per particle: avoiding reduction and repeated stencil
 * construction pays off when paired with gather_particle's row contraction.
 * The size threshold is a scheduling choice, not a restriction on tensor rank
 * or kernel physics; large derivative bundles retain cooperative gathering.
 *
 * Exact policy-type checks prevent derived/custom policies from silently losing
 * their own interpolation semantics. Unsupported policies or executors fall
 * back to GatherParticles. Views are captured by value, but their buffers must
 * outlive the queued work. This function submits work without synchronizing.
 */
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
    // Small result vectors can avoid warp reductions and repeated stencil
    // construction. Large derivative bundles retain cooperative gathering.
    if constexpr (Result::size > 4 && SumExecutionPolicy<Executor> &&
                  (
                      requires {
                          requires std::same_as<Interpolation,
                                                typename Interpolation::separable_interpolation>;
                      } ||
                      requires {
                          requires std::same_as<Interpolation,
                                                typename Interpolation::dispatched_interpolation>;
                      }))
    {
        libewald::execution::dispatch_sum_partitions(
            executor,
            [&](auto width)
            {
                using Task = GatherStencilSum<Interpolation,
                                              Positions,
                                              Results,
                                              Mesh,
                                              Result,
                                              Add,
                                              decltype(width)::value>;
                executor.reduce_sum(positions.size(),
                                    Task::partitions,
                                    Task{interpolation, cell, shape, positions, results, mesh});
            });
    }
    else
        executor.for_each(
            positions.size(),
            GatherParticles<Interpolation, Positions, Results, Mesh, Executor, Add>{
                interpolation, cell, shape, shape.point_count(), positions, results, mesh});
}

/** @brief Empty tail terminating a compile-time list of reciprocal output channels.
 * A recursive aggregate keeps device channel captures trivially copyable when
 * their members are, without requiring device-side std::tuple traversal or
 * runtime dispatch. The empty tail lets every nonempty node recurse uniformly.
 */
struct EndModeChannels
{
    /** @brief Accept and ignore a mode application when no channels remain.
     * Matching arbitrary arguments makes the recursion terminate without a
     * branch or special-case call in the preceding channel node.
     */
    template <class... Args>
    LIBEWALD_HOST_DEVICE void apply(const Args&...) const
    {
    }
};
/** @brief One prepared reciprocal operator and its output slice, followed by more channels.
 * All nodes consume the same source spectrum at a mode, but may produce
 * different result tensors. offset is measured in component grids, not scalar
 * elements. operators points to one prepared operator per stored Fourier mode;
 * policy/kernel capture follows the executor's host/device memory rules.
 * This layout lets one loaded source vector feed multiple channel operators
 * and keeps component placement separate from each kernel's mathematics.
 */
template <class Kernel, class Executor, class Tail>
struct ModeChannels
{
    using Real = libewald::detail::kernel_scalar_t<Kernel>;
    typename libewald::execution::Memory<Executor>::template Capture<Kernel> kernel;
    const libewald::detail::prepared_reciprocal_operator_t<Kernel>*          operators;
    std::size_t                                                              offset;
    Tail                                                                     tail;
    /** @brief Apply this channel at one Fourier mode, overwrite its slice, then visit the tail.
     * points is the stored spectral point count per component, which may be a
     * half-spectrum. scale contains the common mesh correction and inverse cell
     * volume; prepared operators supply the kernel-specific response.
     * A zero scale skips the operator but still writes zeros, so excluded modes
     * cannot retain data from an earlier workspace use or evaluate a singular
     * zero-mode operator. Channel slices must be valid and non-overlapping.
     */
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
/** @brief Load one Fourier source vector and apply its prepared output-channel list.
 * Mode-level parallelism gives each invocation exclusive ownership of the same
 * point in every output component grid. Loading source components once before
 * traversing channels avoids repeating mesh reads for each result operator.
 * corrections is the prepared per-mode mesh correction (zero for excluded
 * modes); inverse_volume supplies the common cell-volume normalization. Both
 * input and output use component-major stored spectral indexing.
 */
template <class Source, class Channels, class SourceMesh, class ResultMesh>
struct ApplyMeshModes
{
    using Real = typename Source::value_type;
    std::size_t points;
    const Real* corrections;
    Real        inverse_volume;
    Channels    channels;
    SourceMesh  input;
    ResultMesh  output;
    /** @brief Evaluate all channels for one stored mode, including explicit zero writes.
     * Excluded modes need neither source loads nor prepared-operator reads.
     * They must still pass through the channel list to clear their output
     * slices before the inverse FFT; merely skipping them would reuse stale
     * coefficients from previous evaluations.
     */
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

}  // namespace libewald::mesh
