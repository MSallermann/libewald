#pragma once
/** @file prepared_plan.hpp
 * @brief C-API bridge for the runtime-sized C++ prepared evaluator.
 */
#include "common.hpp"
namespace libewald::c_api::bridge
{
template <class R, class E, class B>
class PreparedPlan final : public ew_plan
{
    using Core = libewald::PreparedPlan<R, E, B>;
    struct Work final : ew_workspace
    {
        ew_execution                             execution;
        typename Core::Workspace                 core;
        std::vector<std::vector<std::ptrdiff_t>> strides;
        std::vector<ContextPayload>              contexts;
        std::vector<FieldOutput<R>>              outputs;
        Work(const PreparedPlan& p, const E& e)
            : execution(describe(e)), core(p.core_.make_workspace(e)), contexts(p.shapes_.size())
        {
            strides.emplace_back(2);
            strides.emplace_back(p.source_.size() + 1);
            for (const auto& shape : p.shapes_) strides.emplace_back(shape.size() + 1);
            outputs.reserve(p.shapes_.size());
            // Placeholder views are replaced without allocating on each submission.
            for (std::size_t i = 0; i < p.shapes_.size(); ++i)
                outputs.push_back({FieldView<R>::borrow(nullptr, 0, p.shapes_[i], strides[i + 2]),
                                   ContextView(contexts[i])});
        }
    };
    std::vector<std::size_t>              source_;
    std::vector<std::vector<std::size_t>> shapes_;
    std::size_t                           spline_order_;
    ew_scalar_type                        scalar_ = precision<R>;
    Core                                  core_;
    static auto                           kernels(ew_kernel* const* k, std::size_t n)
    {
        std::vector<FieldKernel<R, E>> fields;
        fields.reserve(n);
        for (std::size_t i = 0; i < n; ++i)
            fields.push_back(evaluation::KernelAccess::wrap<R, E, DynamicBSplineInterpolation<R>>(
                std::make_shared<ImportedKernel<R, E>>(k[i])));
        return fields;
    }
    static Core prepare(const ew_cell&         c,
                        const ew_plan_options& o,
                        ew_kernel* const*      k,
                        std::size_t            n,
                        const ew_execution&    x,
                        B                      b)
    {
        const auto e      = executor<E>(x);
        auto       fields = kernels(k, n);
        if (o.method == EW_DIRECT)
            return Core(
                cell<R>(c),
                EwaldCutoffs<R>{static_cast<R>(o.real_cutoff), static_cast<R>(o.reciprocal_cutoff)},
                fields,
                e);
        if constexpr (!std::same_as<B, NoFft>)
            return Core(cell<R>(c),
                        ParticleMeshParameters<R>{
                            {o.grid[0], o.grid[1], o.grid[2]},
                            {static_cast<R>(o.real_cutoff), static_cast<R>(o.reciprocal_cutoff)},
                            differentiation(o.differentiation)},
                        fields,
                        std::move(b),
                        DynamicBSplineInterpolation<R>(o.spline_order),
                        e);
        else
            throw std::invalid_argument("PME is unavailable in this build");
    }
    template <class T>
    static FieldView<T> bind(const ew_tensor_view&        v,
                             std::span<const std::size_t> shape,
                             std::vector<std::ptrdiff_t>& strides,
                             const ew_execution&          e)
    {
        if (v.scalar_type != precision<R> || v.rank != shape.size() + 1 ||
            strides.size() != v.rank || !v.shape || !v.strides ||
            !std::equal(shape.begin(), shape.end(), v.shape + 1))
            throw std::invalid_argument("Tensor shape or scalar type does not match plan");
        memory(v.memory_space, v.device_id, e);
        if (reinterpret_cast<std::uintptr_t>(v.data) % alignof(R))
            throw std::invalid_argument("Tensor pointer is misaligned");
        for (std::size_t i = 0; i < v.rank; ++i)
        {
            if (v.strides[i] % static_cast<std::ptrdiff_t>(sizeof(R)))
                throw std::invalid_argument("Byte stride is not a scalar multiple");
            strides[i] = v.strides[i] / static_cast<std::ptrdiff_t>(sizeof(R));
        }
        return FieldView<T>::borrow(static_cast<T*>(v.data), v.shape[0], shape, strides);
    }

   public:
    PreparedPlan(const ew_cell&         c,
                 const ew_plan_options& o,
                 ew_kernel* const*      k,
                 std::size_t            n,
                 const ew_execution&    e,
                 B                      backend)
        : spline_order_(o.spline_order), core_(prepare(c, o, k, n, e, std::move(backend)))
    {
        const auto& info = k[0]->implementation.info;
        if (info.source_rank)
            source_.assign(info.source_shape, info.source_shape + info.source_rank);
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto& s = k[i]->implementation.info;
            shapes_.emplace_back();
            if (s.result_rank)
                shapes_.back().assign(s.result_shape, s.result_shape + s.result_rank);
        }
    }
    std::unique_ptr<ew_workspace> workspace(const ew_execution& e) const override
    {
        return std::make_unique<Work>(*this, executor<E>(e));
    }
    void update(const ew_cell& c, const ew_execution& e, ew_workspace* scratch) override
    {
        if (scratch)
        {
            auto* work = dynamic_cast<Work*>(scratch);
            if (!work) throw std::invalid_argument("Workspace type mismatch");
            core_.update_cell(cell<R>(c), work->core, executor<E>(e));
        }
        else
            core_.update_cell(cell<R>(c), executor<E>(e));
    }
    void assign_spectrum(const ew_tensor_view& p,
                         const ew_tensor_view& s,
                         ew_workspace&         scratch,
                         const ew_execution&   x) const override
    {
        if constexpr (!std::same_as<B, NoFft>)
        {
            auto* work = dynamic_cast<Work*>(&scratch);
            if (!work) throw std::invalid_argument("Workspace type mismatch");
            static constexpr std::array<std::size_t, 1> shape{3};
            const auto positions = bind<const R>(p, shape, work->strides[0], x);
            const auto sources   = bind<const R>(s, source_, work->strides[1], x);
            core_.assign_source_spectrum(positions, sources, work->core, executor<E>(x));
        }
        else
            throw StatusError(EW_UNSUPPORTED, "PME is unavailable in this build");
    }
    ew_kernel_spectrum spectrum(const ew_workspace& scratch, const ew_execution& x) const override
    {
        if constexpr (!std::same_as<B, NoFft>)
        {
            const auto* work = dynamic_cast<const Work*>(&scratch);
            if (!work) throw std::invalid_argument("Workspace type mismatch");
            // Validate execution placement as well as plan/workspace identity.
            (void)executor<E>(x);
            if (work->execution.backend != x.backend || work->execution.device_id != x.device_id)
                throw std::invalid_argument("Spectrum executor placement mismatch");
            const auto view = core_.source_spectrum(work->core);
            return {{const_cast<R*>(view.coefficients.data()), view.coefficients.size()},
                    describe(view.cell),
                    {view.grid.x, view.grid.y, view.grid.z},
                    view.components,
                    spline_order_,
                    scalar_,
                    x.backend,
                    x.device_id,
                    static_cast<ew_fft_transform>(view.transform),
                    static_cast<ew_mesh_differentiation>(view.differentiation)};
        }
        else
            throw StatusError(EW_UNSUPPORTED, "PME is unavailable in this build");
    }
    void evaluate(ew_stage                stage,
                  const ew_tensor_view&   p,
                  const ew_tensor_view&   s,
                  const ew_output*        out,
                  std::size_t             count,
                  const ew_neighbor_view* neighbors,
                  ew_workspace&           scratch,
                  const ew_execution&     x,
                  ew_write_mode           write) const override
    {
        auto* work = dynamic_cast<Work*>(&scratch);
        if (!work || count != shapes_.size() || work->outputs.size() != count || !out)
            throw std::invalid_argument("Workspace or output count mismatch");
        const auto                                  e = executor<E>(x);
        static constexpr std::array<std::size_t, 1> position_shape{3};
        const auto positions = bind<const R>(p, position_shape, work->strides[0], x);
        const auto sources   = bind<const R>(s, source_, work->strides[1], x);
        for (std::size_t i = 0; i < count; ++i)
        {
            const auto* c = out[i].context;
            work->contexts[i] =
                c ? ContextPayload{c->schema.c_str(), c->data, c->size} : ContextPayload{};
            work->outputs[i].field = bind<R>(out[i].field, shapes_[i], work->strides[i + 2], x);
        }
        EvaluationNeighbors rows = AllPairsNeighborList(positions.size());
        if (stage == EW_COMPLETE || stage == EW_REAL_SPACE)
        {
            if (!neighbors || neighbors->particle_count != positions.size())
                throw std::invalid_argument("Explicit matching neighbors required");
            if (neighbors->kind == EW_CSR_IMAGE_NEIGHBORS)
            {
                memory(neighbors->memory_space, neighbors->device_id, x);
                if (!neighbors->offsets) throw std::invalid_argument("Null CSR storage");
                if (positions.size() != 0 &&
                    (!neighbors->source_indices || !neighbors->translation_indices))
                    throw std::invalid_argument("Null image index storage");
                if (!neighbors->translations && neighbors->translation_count != 0)
                    throw std::invalid_argument("Null translation storage");
            }
            rows = libewald::c_api::bridge::neighbors(*neighbors);
        }
        core_.evaluate_into(positions,
                            sources,
                            work->outputs,
                            work->core,
                            rows,
                            e,
                            static_cast<EwaldStage>(stage),
                            static_cast<WriteMode>(write));
    }
};
}  // namespace libewald::c_api::bridge
