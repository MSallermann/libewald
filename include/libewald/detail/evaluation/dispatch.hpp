#pragma once
/** @file detail/evaluation/dispatch.hpp
 * @brief Type-erased stage dispatch used by the prepared evaluator.
 *
 * This header is an implementation dependency of ``PreparedPlan``. Numerical
 * work remains instantiated for each concrete kernel model; only the coarse
 * stage boundary is type-erased.
 */
#include <libewald/detail/mesh/differentiated.hpp>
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
#include <typeinfo>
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
    PeriodicCell<Real>  cell;
    Real                cutoff;
    GridShape           grid;
    Interpolation       interpolation;
    FftTransform        transform       = FftTransform::complex;
    MeshDifferentiation differentiation = MeshDifferentiation::spectral;
    std::size_t spectral_points() const { return spectral_grid(grid, transform).point_count(); }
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
             const Executor&                                                     e,
             std::shared_ptr<const libewald::detail::MeshWindow<Real, Executor>> cached_window = {},
             FftTransform        transform       = FftTransform::complex,
             MeshDifferentiation differentiation = MeshDifferentiation::spectral)
        : Base{cell,
               cutoffs.real_space,
               grid,
               std::move(interpolation),
               transform,
               differentiation,
               {},
               {},
               {},
               {},
               {}},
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
                    grid, this->interpolation, e, transform);
            host_k.resize(this->spectral_points());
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
    using G                                                   = GeometryView<Real, Interpolation>;
    virtual ~KernelInterface()                                = default;
    virtual std::span<const std::size_t> source_shape() const = 0;
    virtual std::span<const std::size_t> result_shape() const = 0;
    virtual std::size_t                  result_components() const = 0;
    virtual std::size_t                  mesh_result_components(MeshDifferentiation mode) const
    {
        if (mode != MeshDifferentiation::spectral)
            throw std::invalid_argument("Kernel does not declare a mesh decomposition");
        return result_components();
    }
    virtual std::size_t mesh_source_components(MeshDifferentiation mode) const
    {
        if (mode != MeshDifferentiation::spectral)
            throw std::invalid_argument("Kernel does not declare a mesh decomposition");
        std::size_t count = 1;
        for (auto extent : source_shape()) count *= extent;
        return count;
    }
    /// Preparation-only descriptions of differential channel meaning, not device data.
    virtual std::vector<Real>                  mesh_map_signature(bool) const { return {}; }
    virtual std::unique_ptr<KernelInterface>   prepare(const G&, bool, const Executor&) const = 0;
    virtual Real                               potential_expansion_sign() const               = 0;
    virtual std::unique_ptr<KernelInterface>   prepare_factored(const G&,
                                                                bool,
                                                                const Executor&) const        = 0;
    virtual void                               potential_modes(const G&,
                                                               ComplexView<Real>,
                                                               ComplexView<Real>,
                                                               const Executor&) const         = 0;
    virtual void                               expand_potential(const G&,
                                                                ComplexView<Real>,
                                                                ComplexView<Real>,
                                                                const Executor&) const        = 0;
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
                                                       SpatialView<Real>,
                                                       const Executor&) const                 = 0;
    virtual void modes(const G&, ComplexView<Real>, ComplexView<Real>, const Executor&) const = 0;
    virtual const std::type_info& reciprocal_output_layout() const                            = 0;
    virtual void                  gather(const G&,
                                         const FieldView<const Real>&,
                                         const FieldView<Real>&,
                                         SpatialView<Real>,
                                         WriteMode,
                                         const Executor&) const                               = 0;
    virtual void                  local(const G&,
                                        const FieldView<const Real>&,
                                        const FieldView<const Real>&,
                                        const FieldOutput<Real>&,
                                        const EvaluationNeighbors&,
                                        EwaldStage,
                                        WriteMode,
                                        const Executor&) const                                = 0;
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
    using Interface = KernelInterface<Real, Executor, Interpolation>;
    std::unique_ptr<Interface> potential_;
    using Differential = libewald::detail::DifferentialMeshStorage<Kernel, Executor, Interpolation>;
    std::unique_ptr<Differential>          differential_;
    typename Memory::template Buffer<Real> expansion_;
    static constexpr bool factorizable = requires(const Kernel& kernel, const Tensor<Real, 3>& k) {
        typename Kernel::reciprocal_potential_kernel;
        requires std::same_as<Kernel, typename Kernel::reciprocal_potential_kernel>;
        kernel.reciprocal_potential();
        kernel.potential_expansion(k);
        kernel.potential_expansion_sign();
    };

   public:
    /// One scalar input per mode, expanded only after all source ranks are summed.
    struct ExpandPotential
    {
        ComplexView<const Real>   factors;
        ComplexView<Real>         input, output;
        std::size_t               points;
        LIBEWALD_HOST_DEVICE void operator()(std::size_t i) const
        {
            const Real real = input.real(i), imaginary = input.imaginary(i);
            for (std::size_t c = 0; c < Result::size; ++c)
            {
                const Real fr                    = factors.real(c * points + i);
                const Real fi                    = factors.imaginary(c * points + i);
                output.real(c * points + i)      = fr * real - fi * imaginary;
                output.imaginary(c * points + i) = fr * imaginary + fi * real;
            }
        }
    };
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
    Real potential_expansion_sign() const override
    {
        if constexpr (factorizable)
            return kernel_.potential_expansion_sign();
        else
            throw std::invalid_argument("Kernel does not support scalar-potential accumulation");
    }
    std::unique_ptr<Interface> prepare_factored(const G&        g,
                                                bool            expand,
                                                const Executor& e) const override
    {
        if constexpr (factorizable)
        {
            auto result    = std::make_unique<KernelModel>(kernel_);
            auto potential = kernel_.reciprocal_potential();
            static_assert(decltype(potential)::result_type::size == 1);
            result->potential_ =
                KernelModel<decltype(potential), Executor, Interpolation>(potential).prepare(
                    g, true, e);
            if (expand)
            {
                // Include every grid mode: other sources can have a larger cutoff.
                const auto        points = g.spectral_points();
                std::vector<Real> factors(2 * points * Result::size);
                ComplexView<Real> field(factors.data(), points * Result::size);
                const auto        stored = spectral_grid(g.grid, g.transform);
                for (std::size_t i = 0; i < points; ++i)
                {
                    const auto f = grid_frequency(
                        g.grid, i / (stored.y * stored.z), (i / stored.z) % stored.y, i % stored.z);
                    const auto value = kernel_.potential_expansion(
                        integer_combination(g.cell.reciprocal_lattice(), f.x, f.y, f.z));
                    // Match mesh storage so adjacent CUDA lanes read adjacent factors.
                    for (std::size_t c = 0; c < Result::size; ++c)
                    {
                        field.real(c * points + i)      = value.real.data()[c];
                        field.imaginary(c * points + i) = value.imaginary.data()[c];
                    }
                }
                result->expansion_ = Memory::upload(factors, e);
            }
            return result;
        }
        else
            throw std::invalid_argument("Kernel does not support scalar-potential accumulation");
    }
    void potential_modes(const G&          g,
                         ComplexView<Real> input,
                         ComplexView<Real> output,
                         const Executor&   e) const override
    {
        potential_->modes(g, input, output, e);
    }
    void expand_potential(const G&          g,
                          ComplexView<Real> input,
                          ComplexView<Real> output,
                          const Executor&   e) const override
    {
        e.for_each(
            g.spectral_points(),
            ExpandPotential{
                {expansion_.data(), expansion_.size() / 2}, input, output, g.spectral_points()});
    }
    const Kernel&                kernel() const noexcept { return kernel_; }
    std::span<const std::size_t> source_shape() const override { return Source::extents; }
    std::span<const std::size_t> result_shape() const override { return Result::extents; }
    std::size_t                  result_components() const override
    {
        return mesh_result_components(differential_ ? MeshDifferentiation::mesh_weights
                                                    : MeshDifferentiation::spectral);
    }
    std::size_t mesh_result_components(MeshDifferentiation mode) const override
    {
        if (mode == MeshDifferentiation::spectral) return Result::size;
        if constexpr (libewald::detail::MeshDecomposable<Kernel>)
            return Differential::ResultMap::input_components;
        else
            throw std::invalid_argument("Kernel does not declare a mesh decomposition");
    }
    std::size_t mesh_source_components(MeshDifferentiation mode) const override
    {
        if (mode == MeshDifferentiation::spectral) return Source::size;
        if constexpr (libewald::detail::MeshDecomposable<Kernel>)
            return Differential::SourceMap::output_components;
        else
            throw std::invalid_argument("Kernel does not declare a mesh decomposition");
    }
    std::vector<Real> mesh_map_signature(bool source) const override
    {
        std::vector<Real> signature;
        if constexpr (libewald::detail::MeshDecomposable<Kernel>)
        {
            const auto decomposition = kernel_.mesh_decomposition();
            const auto append        = [&](const auto& map)
            {
                map.validate();
                signature = {Real(map.input_components), Real(map.output_components)};
                for (std::size_t t = 0; t < map.term_count; ++t)
                {
                    const auto& term = map.terms[t];
                    signature.insert(signature.end(),
                                     {Real(term.input),
                                      Real(term.output),
                                      Real(term.orders[0]),
                                      Real(term.orders[1]),
                                      Real(term.orders[2]),
                                      term.coefficient});
                }
            };
            if (source)
                append(decomposition.source);
            else
                append(decomposition.result);
        }
        return signature;
    }
    const std::type_info& reciprocal_output_layout() const override
    {
        // A shared tag explicitly promises identical component meaning and ordering.
        if constexpr (requires { typename Kernel::reciprocal_output_layout; })
            return typeid(typename Kernel::reciprocal_output_layout);
        else if constexpr (requires { typename Kernel::result_layout; })
            return typeid(typename Kernel::result_layout);
        else
            return typeid(Kernel);
    }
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
        Memory::validate(expansion_, executor);
        if (potential_) potential_->validate(executor);
        if constexpr (libewald::detail::MeshDecomposable<Kernel>)
            if (differential_) differential_->validate(executor);
    }
    void prepare_storage(const G& geometry, bool mesh, const Executor& executor)
    {
        if (mesh && geometry.differentiation == MeshDifferentiation::mesh_weights)
        {
            if constexpr (libewald::detail::MeshDecomposable<Kernel>)
                differential_ = std::make_unique<Differential>(kernel_, geometry, executor);
            else
                throw std::invalid_argument("Kernel does not declare a mesh decomposition");
            return;
        }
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
                 SpatialView<Real>            input,
                 const Executor&              e) const override
    {
        const auto p = RuntimeField<Tensor<Real, 3>>::view(positions);
        const auto s = RuntimeField<Source>::view(sources);
        if constexpr (libewald::detail::MeshDecomposable<Kernel>)
            if (differential_)
            {
                differential_->scatter(g, p, s, input, e);
                return;
            }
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
        if constexpr (libewald::detail::MeshDecomposable<Kernel>)
            if (differential_)
            {
                differential_->modes(g, input, output, e);
                return;
            }
        if constexpr (batch_reciprocal)
        {
            if (reciprocal_.batch)
            {
                const auto count = g.spectral_points();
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
        e.for_each(g.spectral_points(),
                   libewald::detail::
                       ApplyMeshModes<Source, Channels, ComplexView<Real>, ComplexView<Real>>{
                           g.spectral_points(),
                           g.corrections.data(),
                           Real{1} / g.cell.volume(),
                           {kernel_, operators_.data(), 0, {}},
                           input,
                           output});
    }
    void gather(const G&                     g,
                const FieldView<const Real>& positions,
                const FieldView<Real>&       output,
                SpatialView<Real>            mesh,
                WriteMode                    write,
                const Executor&              e) const override
    {
        const auto p = RuntimeField<Tensor<Real, 3>>::view(positions);
        auto       r = RuntimeField<Result>::view(output);
        if constexpr (libewald::detail::MeshDecomposable<Kernel>)
            if (differential_)
            {
                if (write == WriteMode::add)
                    differential_->template gather<true>(g, p, r, mesh, e);
                else
                    differential_->template gather<false>(g, p, r, mesh, e);
                return;
            }
        const auto run = [&]<bool Add>()
        {
            if constexpr (HostExecutionPolicy<Executor>)
                libewald::detail::submit_mesh_gather<Add>(
                    g.interpolation, g.cell, g.grid, p, mesh, r, e);
            else
                libewald::detail::submit_device_gather<Result, Add>(
                    g.interpolation, g.cell, g.grid, p, r, mesh, e);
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
        };
        if (write == WriteMode::add)
            run.template operator()<true>();
        else
            run.template operator()<false>();
    }
};

}  // namespace detail::evaluation
}  // namespace libewald
