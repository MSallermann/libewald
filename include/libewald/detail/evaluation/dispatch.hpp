#pragma once
/** @file detail/evaluation/dispatch.hpp
 * @brief Type-erased stage dispatch used by the prepared evaluator.
 *
 * This header is an implementation dependency of ``PreparedPlan``. Numerical
 * work remains instantiated for each concrete kernel model; only the coarse
 * stage boundary is type-erased.
 */
#include <libewald/detail/mesh/tasks.hpp>
#include <libewald/ewald/evaluation/config.hpp>
#include <libewald/ewald/evaluation/field.hpp>
#include <libewald/ewald/mesh/dynamic_interpolation.hpp>
#include <libewald/ewald/mesh/fft.hpp>
#include <libewald/ewald/mesh/parameters.hpp>
#include <libewald/ewald/summation/concepts.hpp>
#include <libewald/execution/algorithms.hpp>
#include <memory>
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
};
template <class Real, class Executor, class Interpolation>
struct Geometry : GeometryView<Real, Interpolation>
{
    using Base   = GeometryView<Real, Interpolation>;
    using Memory = libewald::detail::ExecutionMemory<Executor>;
    using Vector = Tensor<Real, 3>;
    std::vector<Vector>                      host_k;
    std::vector<Real>                        host_c;
    typename Memory::template Buffer<Vector> device_k, device_t;
    typename Memory::template Buffer<Real>   device_c;
    Geometry(PeriodicCell<Real> cell,
             EwaldCutoffs<Real> cutoffs,
             GridShape          grid,
             Interpolation      interpolation,
             bool               mesh,
             const Executor&    e)
        : Base{cell, cutoffs.real_space, grid, std::move(interpolation), {}, {}, {}, {}, {}}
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
            host_k.resize(grid.point_count());
            host_c   = libewald::detail::prepare_mesh_modes(cell,
                                                            grid,
                                                            cutoffs.reciprocal_space,
                                                            this->interpolation,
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
    using Operator = typename libewald::detail::ReciprocalPreparation<Kernel>::type;
    Kernel                                     kernel_;
    typename Memory::template Buffer<Operator> operators_;
    struct Work final : Scratch<Executor>
    {
        typename Memory::template Buffer<SplitComplexOperator<Source>> factors;
        typename Memory::template Buffer<SplitComplexOperator<Result>> modes;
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
        if (mesh)
        {
            std::vector<Operator> operators(count);
            for (std::size_t i = 0; i < count; ++i)
                if (geometry.host_corrections[i] != Real{0})
                    operators[i] = libewald::detail::ReciprocalPreparation<Kernel>::prepare(
                        kernel_, geometry.host_wavevectors[i]);
            operators_ = Memory::upload(std::move(operators), executor);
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
        executor.for_each(geometry.wavevectors.size(),
                          libewald::detail::ApplyStructureFactor<Kernel, Executor>{
                              static_cast<const SplitComplexOperator<Source>*>(factors),
                              {kernel_, geometry.wavevectors.data(), work.modes.data()}});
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
        const auto r   = RuntimeField<Result>::view(output);
        const auto run = [&]<bool Add>()
        {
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
                            using Rows     = std::remove_cvref_t<decltype(bound_rows)>;
                            using Operator = typename Kernel::real_space_operator_type;
                            if constexpr (libewald::detail::TensorArgument<Operator> &&
                                          std::default_initializable<Operator>)
                            {
                                const auto layout =
                                    libewald::detail::optional_contraction_layout(Operator{}, s[0]);
                                using Layout = std::remove_cvref_t<decltype(layout)>;
                                e.for_each(
                                    p.size(),
                                    libewald::detail::RealSpaceTarget<Kernel,
                                                                      decltype(p),
                                                                      decltype(s),
                                                                      Rows,
                                                                      decltype(r),
                                                                      Executor,
                                                                      Layout,
                                                                      Add>{
                                        g.cell, kernel_, g.cutoff, p, s, bound_rows, r, layout});
                            }
                            else
                            {
                                e.for_each(
                                    p.size(),
                                    libewald::detail::RealSpaceTarget<
                                        Kernel,
                                        decltype(p),
                                        decltype(s),
                                        Rows,
                                        decltype(r),
                                        Executor,
                                        libewald::detail::NoPreparedContractionLayout,
                                        Add>{g.cell, kernel_, g.cutoff, p, s, bound_rows, r, {}});
                            }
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
                typename Kernel::self_operator_type op;
                kernel_.self(libewald::detail::kernel_output(op));
                const Result zero{};
                if constexpr (libewald::detail::TensorArgument<typename Kernel::self_operator_type>)
                {
                    const auto layout = libewald::detail::optional_contraction_layout(op, s[0]);
                    using Layout      = std::remove_cvref_t<decltype(layout)>;
                    e.for_each(s.size(),
                               libewald::detail::SelfAndZeroCorrection<Kernel,
                                                                       decltype(s),
                                                                       decltype(r),
                                                                       Executor,
                                                                       Add,
                                                                       Layout>{
                                   kernel_, op, zero, s, r, layout});
                }
                else
                {
                    e.for_each(
                        s.size(),
                        libewald::detail::
                            SelfAndZeroCorrection<Kernel, decltype(s), decltype(r), Executor, Add>{
                                kernel_, op, zero, s, r, {}});
                }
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
        };
        if (write == WriteMode::add)
            run.template operator()<true>();
        else
            run.template operator()<false>();
    }
};

}  // namespace detail::evaluation
}  // namespace libewald
