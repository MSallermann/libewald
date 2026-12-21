#pragma once

/** @file detail/mesh/differentiated.hpp
 * @brief Executor-independent assignment and gathering of differential mesh channels.
 */
#include <libewald/detail/mesh/tasks.hpp>
#include <libewald/ewald/mesh/differential.hpp>

namespace libewald::detail
{
/** @brief Exact-type opt-in prevents derived kernels accidentally inheriting a different law. */
template <class K>
concept MeshDecomposable = requires(const K& kernel) {
    typename K::mesh_decomposition_kernel;
    requires std::same_as<K, typename K::mesh_decomposition_kernel>;
    kernel.mesh_decomposition();
};

template <class Fixed, class Map, class Positions, class Sources>
struct DifferentialScatter
{
    using Real = typename Fixed::scalar_type;
    Fixed                          fixed;
    PeriodicCell<Real>             cell;
    GridShape                      grid;
    const typename Map::term_type* terms;
    std::size_t                    term_count;
    Positions                      positions;
    Sources                        sources;
    std::size_t                    partitions = 1;

    template <class Mesh, class Add>
    LIBEWALD_HOST_DEVICE void operator()(std::size_t index, Mesh mesh, Add add) const
    {
        const auto particle = index / partitions;
        const auto part     = index % partitions;
        const auto stencil =
            derivative_stencil<Map::max_order>(fixed, cell, grid, positions[particle]);
        const auto source  = sources[particle];
        const auto offsets = logical_offsets<0, decltype(source)::rank>(source);
        const auto points  = grid.x * grid.y * grid.z;
        for (std::size_t x = part; x < Fixed::order; x += partitions)
            for (std::size_t y = 0; y < Fixed::order; ++y)
            {
                // Contract source components into z-derivative coefficients
                // once per row, rather than repeating the sparse map at every
                // z point. This works for matrix cores as well as scalar ones.
                Real row_values[Map::output_components][Map::max_order + 1]{};
                for (std::size_t t = 0; t < term_count; ++t)
                {
                    const auto& term = terms[t];
                    const auto& d    = term.orders;
                    const Real  sign = differential_weight_sign<Real>(DifferentialSide::source, d);
                    row_values[term.output][d[2]] +=
                        sign * term.coefficient * source.data()[offsets[term.input]] *
                        stencil.weights[0][d[0]][x] * stencil.weights[1][d[1]][y];
                }
                const auto row = (stencil.indices[0][x] * grid.y + stencil.indices[1][y]) * grid.z;
                for (std::size_t c = 0; c < Map::output_components; ++c)
                {
                    // Resolve padded real/interleaved complex addressing only
                    // once per row. Wrapped z indices still select that row.
                    auto* destination = &mesh.real(c * points + row);
                    for (std::size_t z = 0; z < Fixed::order; ++z)
                    {
                        Real value{};
                        for (std::size_t d = 0; d <= Map::max_order; ++d)
                            value += row_values[c][d] * stencil.weights[2][d][z];
                        add(destination[stencil.indices[2][z] * mesh.value_stride()], value);
                    }
                }
            }
    }
};

template <class Fixed, class Map, class Positions, class Results, class Result, bool Add>
struct DifferentialGather
{
    using Real       = typename Fixed::scalar_type;
    using value_type = Result;
    Fixed                          fixed;
    PeriodicCell<Real>             cell;
    GridShape                      grid;
    const typename Map::term_type* terms;
    std::size_t                    term_count;
    Positions                      positions;
    Results                        results;
    SpatialView<Real>              mesh;
    std::size_t                    partitions;

    LIBEWALD_HOST_DEVICE void accumulate(std::size_t particle,
                                         std::size_t part,
                                         Result&     result) const
    {
        const auto stencil =
            derivative_stencil<Map::max_order>(fixed, cell, grid, positions[particle]);
        const auto points = grid.x * grid.y * grid.z;
        // Contract the contiguous z rows once for every requested derivative.
        // A 55-component bundle then reuses six z contractions instead of
        // rereading the same scalar mesh for every output component.
        for (std::size_t i = part; i < Fixed::order * Fixed::order; i += partitions)
        {
            const auto x   = i / Fixed::order;
            const auto y   = i % Fixed::order;
            const auto row = (stencil.indices[0][x] * grid.y + stencil.indices[1][y]) * grid.z;
            Real       z_values[Map::input_components][Map::max_order + 1]{};
            for (std::size_t c = 0; c < Map::input_components; ++c)
            {
                const auto* values = &mesh.real(c * points + row);
                for (std::size_t z = 0; z < Fixed::order; ++z)
                {
                    const Real value = values[stencil.indices[2][z] * mesh.value_stride()];
                    for (std::size_t d = 0; d <= Map::max_order; ++d)
                        z_values[c][d] += value * stencil.weights[2][d][z];
                }
            }
            for (std::size_t t = 0; t < term_count; ++t)
            {
                const auto& term = terms[t];
                const auto& d    = term.orders;
                result.data()[term.output] += term.coefficient * z_values[term.input][d[2]] *
                                              stencil.weights[0][d[0]][x] *
                                              stencil.weights[1][d[1]][y];
            }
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
    LIBEWALD_HOST_DEVICE void operator()(std::size_t particle) const
    {
        Result result{};
        accumulate(particle, 0, result);
        store(particle, result);
    }
};

/** @brief Dispatch spline order on the host, retaining concrete CUDA task types. */
template <class Interpolation, class Visitor>
void visit_differential_interpolation(const Interpolation& interpolation, Visitor visitor)
{
    if constexpr (requires {
                      requires std::same_as<Interpolation,
                                            typename Interpolation::dispatched_interpolation>;
                  })
    {
        // These callbacks launch work and are host-only. Do not pass them to
        // the host/device visit() used inside CUDA numerical tasks.
        using Real = typename Interpolation::scalar_type;
        switch (interpolation.order())
        {
            case 1:
                visitor(BSplineMeshInterpolation<1, Real>{});
                break;
            case 2:
                visitor(BSplineMeshInterpolation<2, Real>{});
                break;
            case 3:
                visitor(BSplineMeshInterpolation<3, Real>{});
                break;
            case 4:
                visitor(BSplineMeshInterpolation<4, Real>{});
                break;
            case 5:
                visitor(BSplineMeshInterpolation<5, Real>{});
                break;
            case 6:
                visitor(BSplineMeshInterpolation<6, Real>{});
                break;
            case 7:
                visitor(BSplineMeshInterpolation<7, Real>{});
                break;
            case 8:
                visitor(BSplineMeshInterpolation<8, Real>{});
                break;
        }
    }
    else
        visitor(interpolation);
}

template <class Kernel, class Executor, class Interpolation, bool = MeshDecomposable<Kernel>>
struct DifferentialMeshStorage
{
};

/** @brief Prepared maps and core operators; no particle-sized cache or hidden host work. */
template <class Kernel, class Executor, class Interpolation>
struct DifferentialMeshStorage<Kernel, Executor, Interpolation, true>
{
    using Real          = kernel_scalar_t<Kernel>;
    using Memory        = ExecutionMemory<Executor>;
    using Decomposition = decltype(std::declval<Kernel>().mesh_decomposition());
    using SourceMap     = decltype(std::declval<Decomposition>().source);
    using ResultMap     = decltype(std::declval<Decomposition>().result);
    using Core          = decltype(std::declval<Decomposition>().core);
    using Operator      = prepared_reciprocal_operator_t<Core>;
    using Source        = typename Core::source_type;
    using Result        = typename Kernel::result_type;
    static_assert(SourceMap::input_components == Kernel::source_type::size);
    static_assert(SourceMap::output_components == Source::size);
    static_assert(ResultMap::input_components == Core::result_type::size);
    static_assert(ResultMap::output_components == Result::size);
    using PreparedSource = decltype(prepare_fractional(
        std::declval<SourceMap>(), std::declval<PeriodicCell<Real>>(), std::declval<GridShape>()));
    using PreparedResult = decltype(prepare_fractional(
        std::declval<ResultMap>(), std::declval<PeriodicCell<Real>>(), std::declval<GridShape>()));
    typename Memory::template Buffer<typename PreparedSource::term_type> source_terms;
    typename Memory::template Buffer<typename PreparedResult::term_type> result_terms;
    typename Memory::template Buffer<Operator>                           operators;
    Core                                                                 core;

    template <class Geometry>
    DifferentialMeshStorage(const Kernel&   kernel,
                            const Geometry& geometry,
                            const Executor& executor)
        : core(kernel.mesh_decomposition().core)
    {
        auto decomposition = kernel.mesh_decomposition();
        visit_differential_interpolation(
            geometry.interpolation,
            [&]<class Fixed>(Fixed)
            {
                if constexpr (requires {
                                  derivative_stencil<SourceMap::max_order>(
                                      std::declval<const Fixed&>(),
                                      geometry.cell,
                                      geometry.grid,
                                      Tensor<Real, 3>{});
                              })
                {
                    if (Fixed::order < std::max(SourceMap::max_order, ResultMap::max_order) + 2)
                        throw std::invalid_argument(
                            "Spline order must be at least derivative order plus two");
                }
                else
                    throw std::invalid_argument(
                        "Interpolation does not provide differentiated weights");
            });
        const auto source = prepare_fractional(decomposition.source, geometry.cell, geometry.grid);
        const auto result = prepare_fractional(decomposition.result, geometry.cell, geometry.grid);
        source_terms =
            Memory::upload(std::vector<typename PreparedSource::term_type>(
                               source.terms.begin(), source.terms.begin() + source.term_count),
                           executor);
        result_terms =
            Memory::upload(std::vector<typename PreparedResult::term_type>(
                               result.terms.begin(), result.terms.begin() + result.term_count),
                           executor);
        // Preparation is infrequent. Uploading prepared maps keeps arbitrary host-constructible
        // core operators usable; their apply() remains an executor/device operation.
        const auto  count = geometry.host_wavevectors.size();
        std::size_t first = 0;
        while (first < count && geometry.host_corrections[first] == Real{0}) ++first;
        std::vector<Operator> values;
        if (first < count)
        {
            values.assign(count, core.prepare_reciprocal_space(geometry.host_wavevectors[first]));
            for (std::size_t i = first; i < count; ++i)
                if (geometry.host_corrections[i] != Real{0})
                    values[i] = core.prepare_reciprocal_space(geometry.host_wavevectors[i]);
        }
        operators = Memory::upload(std::move(values), executor);
    }
    void validate(const Executor& executor) const
    {
        Memory::validate(source_terms, executor);
        Memory::validate(result_terms, executor);
        Memory::validate(operators, executor);
    }
    template <class Geometry, class Positions, class Sources>
    void scatter(const Geometry&   g,
                 Positions         positions,
                 Sources           sources,
                 SpatialView<Real> mesh,
                 const Executor&   executor) const
    {
        if constexpr (HostExecutionPolicy<Executor> && requires {
                          g.interpolation.template scatter_differential_slab<PreparedSource>(
                              g.cell,
                              g.grid,
                              source_terms.data(),
                              source_terms.size(),
                              positions,
                              sources,
                              mesh,
                              std::size_t{},
                              std::size_t{});
                      })
        {
            // Each worker owns complete x planes in every core channel. Scanning
            // the particles per slab avoids atomics and particle-sized scratch;
            // SIMD row updates never overlap another worker's writes.
            executor.for_each(mesh.size(), ClearMesh<SpatialView<Real>>{mesh});
            const auto slabs = std::min(executor.concurrency(), g.grid.x);
            executor.for_each(
                slabs,
                [&](std::size_t slab)
                {
                    g.interpolation.template scatter_differential_slab<PreparedSource>(
                        g.cell,
                        g.grid,
                        source_terms.data(),
                        source_terms.size(),
                        positions,
                        sources,
                        mesh,
                        g.grid.x * slab / slabs,
                        g.grid.x * (slab + 1) / slabs);
                });
        }
        else
            visit_differential_interpolation(
                g.interpolation,
                [&](auto fixed)
                {
                    (void)fixed;
                    if constexpr (requires {
                                      requires(decltype(fixed)::order >= SourceMap::max_order + 2);
                                      derivative_stencil<SourceMap::max_order>(
                                          fixed, g.cell, g.grid, Tensor<Real, 3>{});
                                  })
                    {
                        using Task = DifferentialScatter<decltype(fixed),
                                                         PreparedSource,
                                                         Positions,
                                                         Sources>;
                        // A CPU worker amortizes its stencil over the full particle.
                        // GPU workers own x slices for derivative sources, exposing
                        // independent rows without component splitting. Zeroth-order
                        // maps have little contraction work: repeating their stencil
                        // across slices costs more than it saves on larger systems.
                        constexpr auto partitions =
                            HostExecutionPolicy<Executor> || PreparedSource::max_order == 0
                                ? 1
                                : decltype(fixed)::order;
                        ExecutionAlgorithms<Executor>::scatter(positions.size() * partitions,
                                                               Task{fixed,
                                                                    g.cell,
                                                                    g.grid,
                                                                    source_terms.data(),
                                                                    source_terms.size(),
                                                                    positions,
                                                                    sources,
                                                                    partitions},
                                                               mesh,
                                                               executor);
                    }
                });
    }
    template <class Geometry>
    void modes(const Geometry&   g,
               ComplexView<Real> input,
               ComplexView<Real> output,
               const Executor&   executor) const
    {
        using Channels = ModeChannels<Core, Executor, EndModeChannels>;
        executor.for_each(g.spectral_points(),
                          ApplyMeshModes<Source, Channels, ComplexView<Real>, ComplexView<Real>>{
                              g.spectral_points(),
                              g.corrections.data(),
                              Real{1} / g.cell.volume(),
                              {core, operators.data(), 0, {}},
                              input,
                              output});
    }
    template <bool Add, class Geometry, class Positions, class Results>
    void gather(const Geometry&   g,
                Positions         positions,
                Results           results,
                SpatialView<Real> mesh,
                const Executor&   executor) const
    {
        if constexpr (HostExecutionPolicy<Executor> && requires {
                          g.interpolation.preferred_gather_batch_size();
                          g.interpolation.template gather_differential_batch<PreparedResult, Add>(
                              g.cell,
                              g.grid,
                              result_terms.data(),
                              result_terms.size(),
                              positions,
                              mesh,
                              results,
                              std::size_t{},
                              std::size_t{});
                      })
        {
            const auto batch =
                std::max<std::size_t>(1, g.interpolation.preferred_gather_batch_size());
            executor.for_each(
                (positions.size() + batch - 1) / batch,
                [&](std::size_t i)
                {
                    const auto first = i * batch;
                    g.interpolation.template gather_differential_batch<PreparedResult, Add>(
                        g.cell,
                        g.grid,
                        result_terms.data(),
                        result_terms.size(),
                        positions,
                        mesh,
                        results,
                        first,
                        std::min(batch, positions.size() - first));
                });
            return;
        }
        visit_differential_interpolation(
            g.interpolation,
            [&](auto fixed)
            {
                (void)fixed;
                if constexpr (requires {
                                  requires(decltype(fixed)::order >= ResultMap::max_order + 2);
                                  derivative_stencil<ResultMap::max_order>(
                                      fixed, g.cell, g.grid, Tensor<Real, 3>{});
                              })
                {
                    using Task = DifferentialGather<decltype(fixed),
                                                    PreparedResult,
                                                    Positions,
                                                    Results,
                                                    Result,
                                                    Add>;
                    // Small outputs do not amortize a warp's repeated stencil
                    // construction and result reduction. Keep the same row
                    // contractions, but let one worker handle the particle.
                    // Large derivative bundles retain warp-parallel gathering.
                    constexpr bool small_gather = Result::size <= 4 &&
                                                  PreparedResult::input_components <= 4 &&
                                                  PreparedResult::max_order <= 1;
                    auto           submit       = [&](auto width)
                    {
                        constexpr std::size_t partitions = decltype(width)::value;
                        Task                  task{fixed,
                                                   g.cell,
                                                   g.grid,
                                                   result_terms.data(),
                                                   result_terms.size(),
                                                   positions,
                                                   results,
                                                   mesh,
                                                   partitions};
                        if constexpr (partitions == 1)
                            executor.for_each(positions.size(), task);
                        else
                            executor.reduce_sum(positions.size(), partitions, task);
                    };
                    if constexpr (HostExecutionPolicy<Executor> || small_gather)
                        submit(std::integral_constant<std::size_t, 1>{});
                    else
                        dispatch_sum_partitions(executor, submit);
                }
            });
    }
};
}  // namespace libewald::detail
