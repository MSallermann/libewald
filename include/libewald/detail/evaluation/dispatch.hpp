#pragma once
/** @file detail/evaluation/dispatch.hpp
 * @brief Type-erased stage dispatch used by the prepared evaluator.
 *
 * This header is an implementation dependency of ``PreparedPlan``. Numerical
 * work remains instantiated for each concrete kernel model; only the coarse
 * stage boundary is type-erased.
 */
#include <libewald/detail/mesh/prepare.hpp>
#include <libewald/detail/mesh/tasks.hpp>
#include <libewald/ewald/evaluation/config.hpp>
#include <libewald/ewald/evaluation/field.hpp>
#include <libewald/ewald/mesh/dynamic_interpolation.hpp>
#include <libewald/ewald/mesh/fft.hpp>
#include <libewald/ewald/mesh/parameters.hpp>
#include <libewald/ewald/summation/concepts.hpp>
#include <libewald/execution/algorithms.hpp>
#include <memory>
#include <stdexcept>
#include <variant>
namespace libewald
{
/** @brief Explicit all-pairs or borrowed image-aware candidate rows. */
using EvaluationNeighbors = std::variant<AllPairsNeighborList, ExternalNeighborList>;
namespace detail::evaluation
{
template <class Real, class Interpolation>
struct GeometryView
{
    using Vector = Tensor<Real, 3>;
    PeriodicCell<Real>      cell;
    Real                    cutoff;
    GridShape               grid;
    Interpolation           interpolation;
    std::span<const Vector> host_wavevectors;
    std::span<const Real>   host_corrections;
    std::span<const Vector> wavevectors, translations;
    std::span<const Real>   corrections;
    BoundaryGeometry<Real>  boundary;
};
template <class Real, class Executor, class Interpolation>
struct Geometry : GeometryView<Real, Interpolation>
{
    using Base   = GeometryView<Real, Interpolation>;
    using Memory = libewald::detail::ExecutionMemory<Executor>;
    using Vector = Tensor<Real, 3>;
    std::vector<Vector>                                                 host_k;
    std::vector<Real>                                                   host_c;
    typename Memory::template Buffer<Vector>                            device_k, device_t;
    typename Memory::template Buffer<Real>                              device_c;
    std::shared_ptr<const libewald::detail::MeshWindow<Real, Executor>> window;
    Geometry(PeriodicCell<Real>                                                  cell,
             EwaldCutoffs<Real>                                                  cutoffs,
             GridShape                                                           grid,
             Interpolation                                                       interpolation,
             bool                                                                mesh,
             BoundaryParameters<Real>                                            boundary,
             const Executor&                                                     e,
             std::shared_ptr<const libewald::detail::MeshWindow<Real, Executor>> cached_window = {})
        : Base{cell,
               cutoffs.real_space,
               grid,
               std::move(interpolation),
               {},
               {},
               {},
               {},
               {},
               detail::prepare_boundary_geometry(cell, boundary)},
          window(std::move(cached_window))
    {
        libewald::detail::validate_cutoff(cutoffs.real_space);
        libewald::detail::validate_cutoff(cutoffs.reciprocal_space);
        device_t = Memory::upload(real_space_lattice_translations(cell, cutoffs.real_space), e);
        if (!mesh)
        {
            host_k   = reciprocal_space_vectors(cell, cutoffs.reciprocal_space);
            device_k = Memory::upload(host_k, e);
        }
        else
        {
            if (!window)
                window = std::make_shared<const libewald::detail::MeshWindow<Real, Executor>>(
                    grid, this->interpolation, e);
            host_k.resize(grid.point_count());
            host_c   = libewald::detail::prepare_mesh_modes(cell,
                                                            grid,
                                                            cutoffs.reciprocal_space,
                                                            *window,
                                                            e,
                                                            [&](std::size_t i, const Vector& k)
                                                            { host_k[i] = k; });
            device_c = Memory::upload(host_c, e);
        }
        this->host_wavevectors = host_k;
        this->host_corrections = host_c;
        this->wavevectors      = {device_k.data(), device_k.size()};
        this->translations     = {device_t.data(), device_t.size()};
        this->corrections      = {device_c.data(), device_c.size()};
    }
    Geometry(PeriodicCell<Real>                                                  cell,
             EwaldCutoffs<Real>                                                  cutoffs,
             GridShape                                                           grid,
             Interpolation                                                       interpolation,
             bool                                                                mesh,
             const Executor&                                                     e,
             std::shared_ptr<const libewald::detail::MeshWindow<Real, Executor>> cached_window = {})
        : Geometry(cell,
                   cutoffs,
                   grid,
                   std::move(interpolation),
                   mesh,
                   cutoffs.boundary,
                   e,
                   std::move(cached_window))
    {
    }
    void release_host()
    {
        this->host_wavevectors = {};
        this->host_corrections = {};
        std::vector<Vector>{}.swap(host_k);
        std::vector<Real>{}.swap(host_c);
    }
    void validate(const Executor& e) const
    {
        Memory::validate(device_k, e);
        Memory::validate(device_t, e);
        Memory::validate(device_c, e);
    }
};

// Only the stage dispatch is erased; numerical tasks retain their concrete kernel.
template <class Executor>
struct Scratch
{
    virtual ~Scratch()                           = default;
    virtual void validate(const Executor&) const = 0;
};
template <class Real, class Executor, class Interpolation>
struct KernelInterface
{
    using G                    = GeometryView<Real, Interpolation>;
    virtual ~KernelInterface() = default;
    virtual std::span<const std::size_t>       source_shape() const                           = 0;
    virtual std::span<const std::size_t>       result_shape() const                           = 0;
    virtual std::size_t                        result_components() const                      = 0;
    virtual std::unique_ptr<KernelInterface>   prepare(const G&, bool, const Executor&) const = 0;
    virtual std::unique_ptr<Scratch<Executor>> make_scratch(const G&,
                                                            bool,
                                                            bool,
                                                            const Executor&) const            = 0;
    virtual void                               validate(const Executor&) const                = 0;
    virtual void                               validate_context(ContextView) const            = 0;
    virtual const void*                        structure(const G&,
                                                         const FieldView<const Real>&,
                                                         const FieldView<const Real>&,
                                                         Scratch<Executor>&,
                                                         const Executor&) const               = 0;
    virtual void                               direct(const G&,
                                                      const FieldView<const Real>&,
                                                      const FieldView<Real>&,
                                                      const void*,
                                                      Scratch<Executor>&,
                                                      WriteMode,
                                                      const Executor&) const                  = 0;
    virtual void                               scatter(const G&,
                                                       const FieldView<const Real>&,
                                                       const FieldView<const Real>&,
                                                       ComplexView<Real>,
                                                       const Executor&) const                 = 0;
    virtual void modes(const G&, ComplexView<Real>, ComplexView<Real>, const Executor&) const = 0;
    virtual void gather(const G&,
                        const FieldView<const Real>&,
                        const FieldView<Real>&,
                        ComplexView<Real>,
                        WriteMode,
                        const Executor&) const                                                = 0;
    virtual void local(const G&,
                       const FieldView<const Real>&,
                       const FieldView<const Real>&,
                       const FieldOutput<Real>&,
                       const EvaluationNeighbors&,
                       EwaldStage,
                       WriteMode,
                       const Executor&) const                                                 = 0;
};
template <class Kernel, class Executor, class Interpolation>
class KernelModel final
    : public KernelInterface<libewald::detail::kernel_scalar_t<Kernel>, Executor, Interpolation>
{
    using Real       = libewald::detail::kernel_scalar_t<Kernel>;
    using G          = GeometryView<Real, Interpolation>;
    using Memory     = libewald::detail::ExecutionMemory<Executor>;
    using Algorithms = libewald::detail::ExecutionAlgorithms<Executor>;
    using Source     = typename Kernel::source_type;
    using Result     = typename Kernel::result_type;
    static_assert(std::same_as<typename Kernel::coordinate_type, Tensor<Real, 3>>);
    static_assert(std::same_as<typename Source::value_type, Real> &&
                  std::same_as<typename Result::value_type, Real>);
    using Operator = libewald::detail::prepared_reciprocal_operator_t<Kernel>;
    static constexpr bool batch_reciprocal =
        HostExecutionPolicy<Executor> && BatchedReciprocalOperator<Operator>;
    libewald::detail::ReciprocalBatchStorage<Operator, batch_reciprocal> reciprocal_;
    Kernel                                                               kernel_;
    typename Memory::template Buffer<Operator>                           operators_;

   public:
    /** @brief Kernel-launch task; public because CUDA requires accessible task types. */
    struct PrepareOperators
    {
        typename Memory::template Capture<Kernel> kernel;
        const Tensor<Real, 3>*                    wavevectors;
        const Real*                               corrections;
        Operator*                                 operators;

        LIBEWALD_HOST_DEVICE void operator()(std::size_t index) const
        {
            if (!corrections || corrections[index] != Real{0})
                operators[index] = kernel.prepare_reciprocal_space(wavevectors[index]);
        }
    };

   private:
    struct Work final : Scratch<Executor>
    {
        typename Memory::template Buffer<SplitComplexOperator<Source>> factors;
        typename Memory::template Buffer<SplitComplexOperator<Result>> modes;
        libewald::detail::ReciprocalBatchWorkspace<Source, Result>     reciprocal;
        void validate(const Executor& e) const override
        {
            Memory::validate(factors, e);
            Memory::validate(modes, e);
        }
    };

   public:
    explicit KernelModel(Kernel kernel) : kernel_(std::move(kernel)) {}
    const Kernel&                kernel() const noexcept { return kernel_; }
    std::span<const std::size_t> source_shape() const override { return Source::extents; }
    std::span<const std::size_t> result_shape() const override { return Result::extents; }
    std::size_t                  result_components() const override { return Result::size; }
    std::unique_ptr<KernelInterface<Real, Executor, Interpolation>> prepare(
        const G& geometry, bool mesh, const Executor& executor) const override
    {
        if (geometry.boundary.condition == BoundaryCondition::slab &&
            !BoundarySummationKernel<Kernel>)
            throw std::invalid_argument(
                "The selected kernel does not provide a slab boundary hook");
        auto result = std::make_unique<KernelModel>(kernel_);
        result->prepare_storage(geometry, mesh, executor);
        return result;
    }
    void validate(const Executor& executor) const override
    {
        Memory::validate(operators_, executor);
    }
    void prepare_storage(const G& geometry, bool mesh, const Executor& executor)
    {
        const auto count = geometry.host_wavevectors.size();
        if (mesh || batch_reciprocal)
        {
            const auto active = [&](std::size_t i)
            { return !mesh || geometry.host_corrections[i] != Real{0}; };
            // Inactive modes are never used; preserve support for prepared maps
            // without default constructors, including a completely inactive grid.
            std::size_t first = 0;
            while (first < count && !active(first)) ++first;
            auto operators = libewald::detail::allocate_prepared_modes<Operator>(
                first < count ? count : 0,
                executor,
                [&] { return kernel_.prepare_reciprocal_space(geometry.host_wavevectors[first]); });
            if constexpr (HostExecutionPolicy<Executor>)
                libewald::detail::prepare_modes(
                    operators.size(),
                    executor,
                    PrepareOperators{kernel_,
                                     geometry.host_wavevectors.data(),
                                     mesh ? geometry.host_corrections.data() : nullptr,
                                     operators.data()});
            else
            {
                auto wavevectors =
                    Memory::upload(std::vector<Tensor<Real, 3>>(geometry.host_wavevectors.begin(),
                                                                geometry.host_wavevectors.end()),
                                   executor);
                libewald::detail::prepare_modes(
                    operators.size(),
                    executor,
                    PrepareOperators{kernel_,
                                     wavevectors.data(),
                                     mesh ? geometry.corrections.data() : nullptr,
                                     operators.data()});
            }
            if constexpr (batch_reciprocal)
            {
                if (!operators.empty())
                {
                    std::vector<Real> scales(count, Real{1});
                    if (mesh)
                        for (std::size_t i = 0; i < count; ++i)
                            scales[i] = geometry.host_corrections[i] / geometry.cell.volume();
                    reciprocal_.batch.emplace(Operator::prepare_batch(operators, scales));
                }
            }
            else
            {
                operators_ = std::move(operators);
            }
        }
    }

    std::unique_ptr<Scratch<Executor>> make_scratch(const G&        g,
                                                    bool            mesh,
                                                    bool            first,
                                                    const Executor& e) const override
    {
        auto work = std::make_unique<Work>();
        if (!mesh)
        {
            if constexpr (batch_reciprocal) work->reciprocal.resize(g.wavevectors.size());
            if (first)
                work->factors = Memory::template allocate<SplitComplexOperator<Source>>(
                    g.wavevectors.size(), e);
            work->modes =
                Memory::template allocate<SplitComplexOperator<Result>>(g.wavevectors.size(), e);
        }
        return work;
    }
    void validate_context(ContextView context) const override
    {
        (void)context.template as<typename Kernel::zero_mode_context_type>();
    }
    const void* structure(const G&                     geometry,
                          const FieldView<const Real>& positions,
                          const FieldView<const Real>& sources,
                          Scratch<Executor>&           scratch,
                          const Executor&              executor) const override
    {
        auto&      work = static_cast<Work&>(scratch);
        const auto p    = RuntimeField<Tensor<Real, 3>>::view(positions);
        const auto s    = RuntimeField<Source>::view(sources);
        executor.reduce_sum(geometry.wavevectors.size(),
                            p.size(),
                            libewald::detail::StructureFactorReduction<
                                Source,
                                decltype(p),
                                decltype(s),
                                libewald::detail::StoreStructureFactor<Source>>{
                                geometry.wavevectors.data(), p, s, {work.factors.data()}});
        return work.factors.data();
    }
    void direct(const G&                     geometry,
                const FieldView<const Real>& positions,
                const FieldView<Real>&       output,
                const void*                  factors,
                Scratch<Executor>&           scratch,
                WriteMode                    write,
                const Executor&              executor) const override
    {
        auto&      work = static_cast<Work&>(scratch);
        const auto p    = RuntimeField<Tensor<Real, 3>>::view(positions);
        const auto r    = RuntimeField<Result>::view(output);
        if constexpr (batch_reciprocal)
        {
            if (reciprocal_.batch)
                libewald::detail::apply_reciprocal_batch(
                    *reciprocal_.batch,
                    static_cast<const SplitComplexOperator<Source>*>(factors),
                    work.modes.data(),
                    geometry.wavevectors.size(),
                    work.reciprocal,
                    executor);
        }
        else
        {
            executor.for_each(geometry.wavevectors.size(),
                              libewald::detail::ApplyStructureFactor<Kernel, Executor>{
                                  static_cast<const SplitComplexOperator<Source>*>(factors),
                                  {kernel_, geometry.wavevectors.data(), work.modes.data()}});
        }
        const auto project = [&]<bool Add>()
        {
            executor.reduce_sum(
                p.size(),
                geometry.wavevectors.size(),
                libewald::detail::ReciprocalProjection<Result, decltype(p), decltype(r), Add>{
                    geometry.wavevectors.data(),
                    work.modes.data(),
                    p,
                    r,
                    Real{1} / geometry.cell.volume()});
        };
        if (write == WriteMode::add)
            project.template operator()<true>();
        else
            project.template operator()<false>();
    }

    void scatter(const G&                     g,
                 const FieldView<const Real>& positions,
                 const FieldView<const Real>& sources,
                 ComplexView<Real>            input,
                 const Executor&              e) const override
    {
        const auto p = RuntimeField<Tensor<Real, 3>>::view(positions);
        const auto s = RuntimeField<Source>::view(sources);
        Algorithms::scatter(
            p.size(),
            libewald::detail::ScatterParticles<Interpolation, decltype(p), decltype(s), Executor>{
                g.interpolation, g.cell, g.grid, g.grid.point_count(), p, s},
            input,
            e);
    }
    void modes(const G&          g,
               ComplexView<Real> input,
               ComplexView<Real> output,
               const Executor&   e) const override
    {
        if constexpr (batch_reciprocal)
        {
            if (reciprocal_.batch)
            {
                const auto count = g.grid.point_count();
                const auto pitch = static_cast<std::ptrdiff_t>(2 * count);
                TensorFieldView<const Real, 2, Source::size> in(input.data(), count, {2, 1, pitch});
                TensorFieldView<Real, 2, Result::size> out(output.data(), count, {2, 1, pitch});
                constexpr std::size_t                  chunk = 128;
                e.for_each(count / chunk + (count % chunk != 0),
                           [&](std::size_t block)
                           {
                               const auto first = block * chunk;
                               reciprocal_.batch->apply(
                                   first, std::min(chunk, count - first), in, out);
                           });
                return;
            }
        }
        using Channels =
            libewald::detail::ModeChannels<Kernel, Executor, libewald::detail::EndModeChannels>;
        e.for_each(g.grid.point_count(),
                   libewald::detail::
                       ApplyMeshModes<Source, Channels, ComplexView<Real>, ComplexView<Real>>{
                           g.grid.point_count(),
                           g.corrections.data(),
                           Real{1} / g.cell.volume(),
                           {kernel_, operators_.data(), 0, {}},
                           input,
                           output});
    }
    void gather(const G&                     g,
                const FieldView<const Real>& positions,
                const FieldView<Real>&       output,
                ComplexView<Real>            mesh,
                WriteMode                    write,
                const Executor&              e) const override
    {
        const auto p   = RuntimeField<Tensor<Real, 3>>::view(positions);
        auto       r   = RuntimeField<Result>::view(output);
        const auto run = [&]<bool Add>()
        {
            if constexpr (HostExecutionPolicy<Executor>)
                libewald::detail::submit_mesh_gather<Add>(
                    g.interpolation, g.cell, g.grid, p, mesh, r, e);
            else
                e.for_each(p.size(),
                           libewald::detail::GatherParticles<Interpolation,
                                                             decltype(p),
                                                             decltype(r),
                                                             ComplexView<Real>,
                                                             Executor,
                                                             Add>{
                               g.interpolation, g.cell, g.grid, g.grid.point_count(), p, r, mesh});
        };
        if (write == WriteMode::add)
            run.template operator()<true>();
        else
            run.template operator()<false>();
    }
    void local(const G&                     g,
               const FieldView<const Real>& positions,
               const FieldView<const Real>& sources,
               const FieldOutput<Real>&     output,
               const EvaluationNeighbors&   neighbors,
               EwaldStage                   stage,
               WriteMode                    write,
               const Executor&              e) const override
    {
        const auto p   = RuntimeField<Tensor<Real, 3>>::view(positions);
        const auto s   = RuntimeField<Source>::view(sources);
        const auto r   = RuntimeField<Result>::view(output.field);
        const auto run = [&]<bool Add>()
        {
            if (stage == EwaldStage::real_space)
            {
                std::visit(
                    [&](const auto& rows)
                    {
                        const auto evaluate_rows = [&](const auto& bound_rows)
                        {
                            libewald::detail::submit_real_space_targets<Add>(
                                g.cell, kernel_, g.cutoff, p, s, bound_rows, r, e);
                        };
                        if constexpr (std::same_as<std::remove_cvref_t<decltype(rows)>,
                                                   AllPairsNeighborList>)
                            evaluate_rows(rows.with_translations(
                                g.translations.data(), g.translations.size(), sizeof(Real)));
                        else
                            evaluate_rows(rows);
                    },
                    neighbors);
            }
            else if (stage == EwaldStage::self)
            {
                const auto   op = kernel_.prepare_self();
                const Result zero{};
                e.for_each(
                    s.size(),
                    libewald::detail::
                        SelfAndZeroCorrection<Kernel, decltype(s), decltype(r), Executor, Add>{
                            op, zero, s, r});
            }
            else if (stage == EwaldStage::zero_mode)
            {
                const auto& context =
                    output.context.template as<typename Kernel::zero_mode_context_type>();
                if (!kernel_.zero_mode_is_uniform())
                    e.for_each(
                        r.size(),
                        libewald::detail::
                            ZeroModeAtPositions<Kernel, decltype(p), decltype(r), Executor, Add>{
                                kernel_, context, p, r});
                else
                {
                    Result value;
                    kernel_.zero_mode(context,
                                      typename Kernel::coordinate_type{},
                                      libewald::detail::kernel_output(value));
                    e.for_each(
                        r.size(),
                        libewald::detail::ZeroModeBroadcast<Result, decltype(r), Executor, Add>{
                            value, r});
                }
            }
            else if (stage == EwaldStage::boundary)
            {
                if constexpr (BoundarySummationKernel<Kernel>)
                {
                    const auto& context =
                        output.context.template as<typename Kernel::zero_mode_context_type>();
                    if (!kernel_.boundary_term_is_uniform())
                        e.for_each(r.size(),
                                   libewald::detail::BoundaryAtPositions<Kernel,
                                                                         decltype(p),
                                                                         decltype(r),
                                                                         Executor,
                                                                         Add>{
                                       kernel_, context, g.boundary, p, r});
                    else
                    {
                        Result value;
                        kernel_.boundary_term(context,
                                              g.boundary,
                                              typename Kernel::coordinate_type{},
                                              libewald::detail::kernel_output(value));
                        e.for_each(
                            r.size(),
                            libewald::detail::ZeroModeBroadcast<Result, decltype(r), Executor, Add>{
                                value, r});
                    }
                }
            }
        };
        if (write == WriteMode::add)
            run.template operator()<true>();
        else
            run.template operator()<false>();
    }
};

}  // namespace detail::evaluation
}  // namespace libewald
