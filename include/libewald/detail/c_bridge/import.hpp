#pragma once
#include <cstring>
#include <libewald/detail/c_bridge/conversion.hpp>
namespace libewald::detail::c_api
{
/** Context metadata stays on the host. A schema name replaces cross-module RTTI. */
struct ContextPayload
{
    const char* schema = nullptr;
    const void* data   = nullptr;
    std::size_t size   = 0;
};

template <class R, class E>
class ImportedKernel final
    : public evaluation::KernelInterface<R, E, DynamicBSplineInterpolation<R>>
{
    using Base = evaluation::KernelInterface<R, E, DynamicBSplineInterpolation<R>>;
    using G    = typename Base::G;
    std::shared_ptr<ew_kernel> owner_;
    ew_kernel_implementation   impl_{};
    std::shared_ptr<void>      prepared_;
    std::size_t                result_components_ = 1;
    struct Work final : evaluation::Scratch<E>
    {
        std::shared_ptr<ew_kernel> owner;
        ew_kernel_implementation   impl;
        std::shared_ptr<void>      prepared;
        std::shared_ptr<void>      state;
        void                       validate(const E& e) const override
        {
            auto           execution = describe(e);
            ew_kernel_call a{};
            a.execution = &execution;
            a.prepared  = prepared.get();
            a.scratch   = state.get();
            check(impl.invoke(impl.object, EW_K_VALIDATE_SCRATCH, &a));
        }
    };
    void call(ew_kernel_operation op, ew_kernel_call& a, const G* g, const E& e) const
    {
        ew_kernel_geometry geometry{};
        if (g) geometry = describe(*g);
        auto execution = describe(e);
        a.geometry     = g ? &geometry : nullptr;
        a.execution    = &execution;
        a.prepared     = prepared_.get();
        check(impl_.invoke(impl_.object, op, &a));
    }
    ew_kernel_mesh_layout mesh_layout(MeshDifferentiation mode) const
    {
        if (!impl_.mesh_layout)
            throw std::invalid_argument("Kernel does not declare a mesh decomposition");
        ew_kernel_mesh_layout layout{};
        check(impl_.mesh_layout(impl_.object, static_cast<ew_mesh_differentiation>(mode), &layout));
        return layout;
    }
    const void* context(ContextView view) const
    {
        const auto& c = view.as<ContextPayload>();
        if (!c.data && impl_.empty_context) return nullptr;
        if (!c.data || !c.schema || std::strcmp(c.schema, impl_.context_type) != 0 ||
            c.size != impl_.context_size ||
            reinterpret_cast<std::uintptr_t>(c.data) % impl_.context_alignment != 0)
            throw std::invalid_argument("Context schema/layout does not match kernel");
        return c.data;
    }

   public:
    explicit ImportedKernel(ew_kernel* kernel)
    {
        check(ew_kernel_implementation_get(kernel, &impl_));
        for (auto extent : result_shape()) result_components_ *= extent;
        ew_kernel_retain(kernel);
        owner_ = std::shared_ptr<ew_kernel>(kernel, ew_kernel_destroy);
    }
    std::span<const std::size_t> source_shape() const override
    {
        return {impl_.info.source_shape, impl_.info.source_rank};
    }
    std::span<const std::size_t> result_shape() const override
    {
        return {impl_.info.result_shape, impl_.info.result_rank};
    }
    std::size_t result_components() const override { return result_components_; }
    std::size_t mesh_result_components(MeshDifferentiation mode) const override
    {
        if (mode == MeshDifferentiation::spectral)
        {
            std::size_t n = 1;
            for (auto extent : result_shape()) n *= extent;
            return n;
        }
        return mesh_layout(mode).result_components;
    }
    std::size_t minimum_mesh_weight_spline_order() const noexcept override
    {
        return impl_.mesh_weight_min_spline_order;
    }
    std::size_t mesh_source_components(MeshDifferentiation mode) const override
    {
        if (mode == MeshDifferentiation::spectral) return Base::mesh_source_components(mode);
        return mesh_layout(mode).source_components;
    }
    std::vector<R> mesh_map_signature(bool source) const override
    {
        auto           layout = mesh_layout(MeshDifferentiation::mesh_weights);
        std::vector<R> signature(source ? layout.source_size : layout.result_size);
        if (source)
        {
            layout.source_signature = signature.data();
            layout.source_capacity  = signature.size();
        }
        else
        {
            layout.result_signature = signature.data();
            layout.result_capacity  = signature.size();
        }
        check(impl_.mesh_layout(impl_.object, EW_DIFFERENTIATION_MESH_WEIGHTS, &layout));
        return signature;
    }
    std::unique_ptr<Base> prepare(const G& g, bool mesh, const E& e) const override
    {
        auto result                = std::make_unique<ImportedKernel>(*this);
        result->result_components_ = mesh_result_components(g.differentiation);
        ew_kernel_call a{};
        a.mesh = mesh;
        call(EW_K_PREPARE, a, &g, e);
        result->prepared_ = std::shared_ptr<void>(a.result_object, impl_.destroy_prepared);
        return result;
    }
    std::unique_ptr<evaluation::Scratch<E>> make_scratch(const G& g,
                                                         bool     mesh,
                                                         bool     first,
                                                         const E& e) const override
    {
        auto work      = std::make_unique<Work>();
        work->owner    = owner_;
        work->impl     = impl_;
        work->prepared = prepared_;
        ew_kernel_call a{};
        a.mesh  = mesh;
        a.first = first;
        call(EW_K_SCRATCH, a, &g, e);
        work->state = std::shared_ptr<void>(a.result_object, impl_.destroy_scratch);
        return work;
    }
    void validate(const E& e) const override
    {
        ew_kernel_call a{};
        call(EW_K_VALIDATE, a, nullptr, e);
    }
    void        validate_context(ContextView view) const override { (void)context(view); }
    const void* structure(const G&                  g,
                          const FieldView<const R>& p,
                          const FieldView<const R>& s,
                          evaluation::Scratch<E>&   scratch,
                          const E&                  e) const override
    {
        ew_kernel_call a{};
        a.positions = describe(p);
        a.sources   = describe(s);
        a.scratch   = static_cast<Work&>(scratch).state.get();
        call(EW_K_STRUCTURE, a, &g, e);
        return a.result_factors;
    }
    void direct(const G&                  g,
                const FieldView<const R>& p,
                const FieldView<R>&       out,
                const void*               factors,
                evaluation::Scratch<E>&   scratch,
                WriteMode                 write,
                const E&                  e) const override
    {
        ew_kernel_call a{};
        a.positions = describe(p);
        a.output    = describe(out);
        a.factors   = factors;
        a.scratch   = static_cast<Work&>(scratch).state.get();
        a.write     = static_cast<ew_write_mode>(write);
        call(EW_K_DIRECT, a, &g, e);
    }
    void scatter(const G&                  g,
                 const FieldView<const R>& p,
                 const FieldView<const R>& s,
                 SpatialView<R>            input,
                 const E&                  e) const override
    {
        ew_kernel_call a{};
        a.positions  = describe(p);
        a.sources    = describe(s);
        a.input_mesh = describe(input);
        call(EW_K_SCATTER, a, &g, e);
    }
    void modes(const G& g, ComplexView<R> in, ComplexView<R> out, const E& e) const override
    {
        ew_kernel_call a{};
        a.input_mesh  = describe(in);
        a.output_mesh = describe(out);
        call(EW_K_MODES, a, &g, e);
    }
    void gather(const G&                  g,
                const FieldView<const R>& p,
                const FieldView<R>&       out,
                SpatialView<R>            mesh,
                WriteMode                 write,
                const E&                  e) const override
    {
        ew_kernel_call a{};
        a.positions   = describe(p);
        a.output      = describe(out);
        a.output_mesh = describe(mesh);
        a.write       = static_cast<ew_write_mode>(write);
        call(EW_K_GATHER, a, &g, e);
    }
    void local(const G&                   g,
               const FieldView<const R>&  p,
               const FieldView<const R>&  s,
               const FieldOutput<R>&      out,
               const EvaluationNeighbors& n,
               EwaldStage                 stage,
               WriteMode                  write,
               const E&                   e) const override
    {
        ew_kernel_call a{};
        a.positions = describe(p);
        a.sources   = describe(s);
        a.output    = describe(out.field);
        a.neighbors = describe(n, describe(e));
        if (stage == EwaldStage::zero_mode) a.context = context(out.context);
        a.stage = static_cast<ew_stage>(stage);
        a.write = static_cast<ew_write_mode>(write);
        call(EW_K_LOCAL, a, &g, e);
    }
};
}  // namespace libewald::detail::c_api
