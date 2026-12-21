#include <cmath>
#include <cstring>
#include <libewald/detail/c_bridge/conversion.hpp>
#include <limits>

#include "handles.hpp"

namespace bridge = libewald::detail::c_api;
namespace
{
thread_local std::string last_error;
void                     require(bool condition, const char* message)
{
    if (!condition) throw std::invalid_argument(message);
}
void precision(ew_scalar_type p)
{
    require(p == EW_FLOAT32 || p == EW_FLOAT64, "Invalid scalar type");
}
void backend(ew_backend b) { require(b == EW_OPENMP || b == EW_CUDA, "Invalid backend"); }
template <class R>
R positive(double x)
{
    R r = static_cast<R>(x);
    require(std::isfinite(r) && r > 0, "Parameter must be positive and representable");
    return r;
}
void positive(double x, ew_scalar_type p)
{
    if (p == EW_FLOAT32)
        (void)positive<float>(x);
    else
        (void)positive<double>(x);
}
}  // namespace
extern "C"
{
    const char* ew_last_error(void) { return last_error.c_str(); }
    uint32_t    ew_abi_version(void) { return EW_ABI_VERSION; }
    ew_status   ew_report_error(ew_status status, const char* message)
    {
        try
        {
            last_error = message ? message : "Unspecified error";
        }
        catch (...)
        {
            last_error.clear();
        }
        return status;
    }
    ew_status ew_executor_create(
        ew_backend b, size_t threads, int device, void* stream, ew_executor** out)
    {
        if (out) *out = nullptr;
        return bridge::protect(
            [&]
            {
                require(out, "Null output handle");
                backend(b);
                ew_execution e{b, threads, device, stream};
                if (b == EW_OPENMP)
                {
                    require(device == -1 && !stream,
                            "CPU executor requires device -1 and null stream");
                    (void)libewald::OpenMPExecutor(threads);
                }
                else
                {
                    require(threads == 0 && device >= 0,
                            "CUDA executor requires threads=0 and a device ordinal");
#ifdef LIBEWALD_C_API_CUDA
                    validate_cuda(e);
#else
                    throw bridge::StatusError(EW_UNSUPPORTED, "CUDA is unavailable in this build");
#endif
                }
                *out = new ew_executor{e};
            });
    }
    ew_status ew_executor_synchronize(const ew_executor* e)
    {
        return bridge::protect(
            [&]
            {
                require(e, "Null executor");
                if (e->execution.backend == EW_OPENMP)
                    bridge::executor<libewald::OpenMPExecutor>(e->execution).synchronize();
#ifdef LIBEWALD_C_API_CUDA
                else
                    synchronize_cuda(e->execution);
#endif
            });
    }
    void ew_executor_destroy(ew_executor* e) { delete e; }
    void ew_kernel_retain(ew_kernel* k)
    {
        if (k) k->references.fetch_add(1, std::memory_order_relaxed);
    }
    void ew_kernel_destroy(ew_kernel* k)
    {
        if (k && k->references.fetch_sub(1, std::memory_order_acq_rel) == 1) delete k;
    }
    ew_status ew_kernel_adopt(const ew_kernel_implementation* impl, ew_kernel** out)
    {
        if (out) *out = nullptr;
        return bridge::protect(
            [&]
            {
                require(out && impl, "Null kernel descriptor/output");
                require(impl->abi_version == EW_ABI_VERSION && impl->struct_size == sizeof(*impl),
                        "Kernel ABI mismatch");
                precision(impl->info.scalar_type);
                backend(impl->info.backend);
                require(impl->object && impl->invoke && impl->destroy_object &&
                            impl->destroy_prepared && impl->destroy_scratch,
                        "Incomplete kernel callbacks");
                require(impl->context_type && *impl->context_type && impl->context_size &&
                            impl->context_alignment &&
                            (impl->context_alignment & (impl->context_alignment - 1)) == 0,
                        "Invalid context schema");
                require(!impl->mesh_weight_min_spline_order || impl->mesh_layout,
                        "Mesh-weight capability requires a layout callback");
                auto       result = std::make_unique<ew_kernel>();
                const auto shape =
                    [](std::size_t rank, const std::size_t* extents, std::vector<std::size_t>& dest)
                {
                    require(rank == 0 || extents, "Null tensor shape");
                    require(rank < SIZE_MAX, "Invalid tensor rank");
                    std::size_t size = 1;
                    for (std::size_t i = 0; i < rank; ++i)
                    {
                        require(extents[i] && size <= SIZE_MAX / extents[i],
                                "Invalid tensor extents");
                        size *= extents[i];
                    }
                    if (rank) dest.assign(extents, extents + rank);
                };
                shape(impl->info.source_rank, impl->info.source_shape, result->source_shape);
                shape(impl->info.result_rank, impl->info.result_shape, result->result_shape);
                result->context_type                     = impl->context_type;
                result->implementation                   = *impl;
                result->implementation.context_type      = result->context_type.c_str();
                result->implementation.info.source_shape = result->source_shape.data();
                result->implementation.info.result_shape = result->result_shape.data();
                *out                                     = result.release();
            });
    }
    ew_status ew_kernel_implementation_get(const ew_kernel* k, ew_kernel_implementation* out)
    {
        return bridge::protect(
            [&]
            {
                require(k && out, "Null kernel/output");
                *out = k->implementation;
            });
    }
    ew_status ew_kernel_get_info(const ew_kernel* k, ew_kernel_info* out)
    {
        return bridge::protect(
            [&]
            {
                require(k && out, "Null kernel/output");
                *out = k->implementation.info;
            });
    }
    ew_status ew_kernel_get_capabilities(const ew_kernel* k, ew_kernel_capabilities* out)
    {
        return bridge::protect(
            [&]
            {
                require(k && out, "Null kernel/output");
                const auto& impl = k->implementation;
                *out             = {impl.mesh_weight_min_spline_order,
                                    8,
                                    impl.spatial_derivative_bundle != nullptr,
                                    impl.reciprocal_strain != nullptr};
            });
    }
    ew_status ew_kernel_spatial_derivative_bundle_create(const ew_kernel* base,
                                                         size_t           derivative_order,
                                                         ew_kernel**      out)
    {
        if (out) *out = nullptr;
        return bridge::protect(
            [&]
            {
                require(base && out, "Null base kernel or output");
                if (!base->implementation.spatial_derivative_bundle)
                {
                    bridge::check(ew_report_error(
                        EW_UNSUPPORTED, "Kernel does not provide spatial derivative bundles"));
                    return;
                }
                bridge::check(base->implementation.spatial_derivative_bundle(
                    &base->implementation, derivative_order, out));
            });
    }
    size_t ew_spatial_derivative_channel_count(size_t order)
    {
        const size_t limit = std::numeric_limits<size_t>::max();
        if (order > limit - 3) return 0;
        size_t factors[] = {order + 1, order + 2, order + 3};
        // Cancel before multiplying: the final binomial coefficient may fit
        // even when its numerator does not.
        for (size_t divisor : {size_t(2), size_t(3)})
            for (auto& factor : factors)
                if (factor % divisor == 0)
                {
                    factor /= divisor;
                    break;
                }
        size_t result = 1;
        for (auto factor : factors)
        {
            if (result > limit / factor) return 0;
            result *= factor;
        }
        return result;
    }
    ew_status ew_spatial_derivative_channel(size_t       max_order,
                                            const size_t index[3],
                                            size_t*      channel)
    {
        if (!index || !channel)
            return ew_report_error(EW_INVALID_ARGUMENT, "Null channel argument");
        if (index[0] > std::numeric_limits<size_t>::max() - index[1] ||
            index[0] + index[1] > std::numeric_limits<size_t>::max() - index[2])
            return ew_report_error(EW_INVALID_ARGUMENT, "Derivative index overflow");
        const size_t order = index[0] + index[1] + index[2];
        if (order > max_order)
            return ew_report_error(EW_INVALID_ARGUMENT, "Derivative order exceeds bundle order");
        const size_t limit  = std::numeric_limits<size_t>::max();
        const size_t offset = order ? ew_spatial_derivative_channel_count(order - 1) : 0;
        if (order && offset == 0)
            return ew_report_error(EW_INVALID_ARGUMENT, "Derivative channel overflow");
        const size_t remainder = order - index[0];
        if (remainder == limit)
            return ew_report_error(EW_INVALID_ARGUMENT, "Derivative index overflow");
        const size_t a = remainder % 2 ? remainder : remainder / 2;
        const size_t b = remainder % 2 ? (remainder + 1) / 2 : remainder + 1;
        if (a > limit / b) return ew_report_error(EW_INVALID_ARGUMENT, "Derivative index overflow");
        const size_t before_x = a * b;
        const size_t tail     = remainder - index[1];
        if (before_x > limit - tail)
            return ew_report_error(EW_INVALID_ARGUMENT, "Derivative index overflow");
        const size_t local = before_x + tail;
        if (offset > limit - local)
            return ew_report_error(EW_INVALID_ARGUMENT, "Derivative channel overflow");
        *channel = offset + local;
        return EW_OK;
    }
    ew_status ew_context_adopt(
        const char* type, void* data, size_t size, ew_destroy_fn destroy, ew_context** out)
    {
        if (out) *out = nullptr;
        return bridge::protect(
            [&]
            {
                require(out && type && *type && data && size && destroy,
                        "Invalid context descriptor");
                auto c     = std::make_unique<ew_context>();
                c->schema  = type;
                c->data    = data;
                c->size    = size;
                c->destroy = destroy;
                *out       = c.release();
            });
    }
    ew_status ew_context_data(ew_context* c, const char* type, size_t size, void** out)
    {
        if (out) *out = nullptr;
        return bridge::protect(
            [&]
            {
                require(out && c && type, "Null context/output");
                require(c->schema == type && c->size == size, "Context schema/layout mismatch");
                *out = c->data;
            });
    }
    void      ew_context_destroy(ew_context* c) { delete c; }
    ew_status ew_neighbor_list_create(ew_scalar_type p, ew_backend b, ew_neighbor_list** out)
    {
        if (out) *out = nullptr;
        return bridge::protect(
            [&]
            {
                require(out, "Null neighbor output");
                precision(p);
                backend(b);
                if (b == EW_OPENMP)
                    *out = make_cpu_neighbors(p).release();
#ifdef LIBEWALD_C_API_CUDA
                else
                    *out = make_cuda_neighbors(p).release();
#else
                else
                    throw bridge::StatusError(EW_UNSUPPORTED, "CUDA is unavailable in this build");
#endif
            });
    }
    ew_status ew_neighbor_list_rebuild(ew_neighbor_list*     list,
                                       const ew_cell*        c,
                                       const ew_tensor_view* p,
                                       double                cutoff,
                                       double                skin,
                                       const ew_executor*    e)
    {
        return bridge::protect(
            [&]
            {
                require(list && c && p && e, "Null neighbor rebuild argument");
                list->rebuild(*c, *p, cutoff, skin, e->execution);
            });
    }
    ew_status ew_neighbor_list_needs_rebuild(const ew_neighbor_list* list,
                                             const ew_cell*          c,
                                             const ew_tensor_view*   p,
                                             double                  cutoff,
                                             const ew_executor*      e,
                                             int*                    result)
    {
        return bridge::protect(
            [&]
            {
                require(list && c && p && e && result, "Null neighbor check argument");
                *result = list->needs_rebuild(*c, *p, cutoff, e->execution);
            });
    }
    ew_status ew_neighbor_list_get_view(const ew_neighbor_list* list, ew_neighbor_view* result)
    {
        return bridge::protect(
            [&]
            {
                require(list && result, "Null neighbor view argument");
                *result = list->view();
            });
    }
    void      ew_neighbor_list_destroy(ew_neighbor_list* list) { delete list; }
    ew_status ew_minimum_particle_mesh_grid(const ew_cell* c, double cutoff, size_t result[3])
    {
        return bridge::protect(
            [&]
            {
                require(c && result, "Null grid argument");
                const auto grid =
                    libewald::minimum_particle_mesh_grid(bridge::cell<double>(*c), cutoff);
                result[0] = grid.x;
                result[1] = grid.y;
                result[2] = grid.z;
            });
    }
    ew_status ew_plan_create(const ew_cell*         c,
                             const ew_plan_options* o,
                             ew_kernel* const*      k,
                             size_t                 count,
                             const ew_executor*     e,
                             ew_plan**              out)
    {
        if (out) *out = nullptr;
        return bridge::protect(
            [&]
            {
                require(c && o && k && e && out && count,
                        "Null plan argument or empty kernel list");
                require(o->abi_version == EW_ABI_VERSION, "Plan ABI mismatch");
                precision(o->scalar_type);
#ifndef LIBEWALD_HAS_FFTW
                if (o->method == EW_PME && e->execution.backend == EW_OPENMP)
                    throw bridge::StatusError(EW_UNSUPPORTED, "FFTW is unavailable in this build");
#endif
                require(o->method == EW_DIRECT || o->method == EW_PME, "Unknown reciprocal method");
                positive(o->real_cutoff, o->scalar_type);
                positive(o->reciprocal_cutoff, o->scalar_type);
                if (o->method == EW_PME)
                {
                    (void)bridge::transform(o->transform);
                    (void)bridge::differentiation(o->differentiation);
                    require(o->spline_order >= 1 && o->spline_order <= 8 &&
                                (e->execution.backend != EW_OPENMP || o->fft_threads > 0),
                            "Invalid spline order or FFT threads");
                }
                for (size_t i = 0; i < count; ++i)
                    require(k[i] && k[i]->implementation.info.scalar_type == o->scalar_type &&
                                k[i]->implementation.info.backend == e->execution.backend,
                            "Kernel precision/backend mismatch");
                if (e->execution.backend == EW_OPENMP)
                    *out = make_cpu_plan(*c, *o, k, count, e->execution).release();
#ifdef LIBEWALD_C_API_CUDA
                else
                    *out = make_cuda_plan(*c, *o, k, count, e->execution).release();
#endif
            });
    }
    void      ew_plan_destroy(ew_plan* p) { delete p; }
    ew_status ew_plan_update_cell(ew_plan* p, const ew_cell* c, const ew_executor* e)
    {
        return bridge::protect(
            [&]
            {
                require(p && c && e, "Null update argument");
                p->update(*c, e->execution, nullptr);
            });
    }
    ew_status ew_plan_update_cell_with_workspace(ew_plan*           p,
                                                 const ew_cell*     c,
                                                 ew_workspace*      w,
                                                 const ew_executor* e)
    {
        return bridge::protect(
            [&]
            {
                require(p && c && w && e, "Null update argument");
                p->update(*c, e->execution, w);
            });
    }
    ew_status ew_workspace_create(const ew_plan* p, const ew_executor* e, ew_workspace** out)
    {
        if (out) *out = nullptr;
        return bridge::protect(
            [&]
            {
                require(p && e && out, "Null workspace argument");
                *out = p->workspace(e->execution).release();
            });
    }
    void      ew_workspace_destroy(ew_workspace* w) { delete w; }
    ew_status ew_plan_assign_source_spectrum(const ew_plan*        p,
                                             const ew_tensor_view* positions,
                                             const ew_tensor_view* sources,
                                             ew_workspace*         w,
                                             const ew_executor*    e)
    {
        return bridge::protect(
            [&]
            {
                require(p && positions && sources && w && e, "Null spectrum assignment argument");
                p->assign_spectrum(*positions, *sources, *w, e->execution);
            });
    }
    ew_status ew_reciprocal_strain_create(const ew_cell*         c,
                                          const ew_plan_options* o,
                                          const ew_kernel*       k,
                                          const ew_tensor_view*  weights,
                                          const ew_executor*     e,
                                          ew_reciprocal_strain** out)
    {
        if (out) *out = nullptr;
        return bridge::protect(
            [&]
            {
                require(c && o && k && e && out, "Null reciprocal strain argument");
                require(o->abi_version == EW_ABI_VERSION && o->method == EW_PME,
                        "Reciprocal reduction requires current PME options");
                require(o->scalar_type == k->implementation.info.scalar_type &&
                            e->execution.backend == k->implementation.info.backend,
                        "Kernel precision/backend mismatch");
                positive(o->reciprocal_cutoff, o->scalar_type);
                require(o->spline_order >= 1 && o->spline_order <= 8, "Invalid spline order");
                (void)bridge::transform(o->transform);
                (void)bridge::differentiation(o->differentiation);
                if (!k->implementation.reciprocal_strain)
                    throw bridge::StatusError(EW_UNSUPPORTED,
                                              "Kernel does not export reciprocal strain reduction");
                auto result = std::make_unique<ew_reciprocal_strain>();
                ew_kernel_retain(const_cast<ew_kernel*>(k));
                result->kernel = {const_cast<ew_kernel*>(k), ew_kernel_destroy};
                bridge::check(k->implementation.reciprocal_strain(k->implementation.object,
                                                                  c,
                                                                  o,
                                                                  weights,
                                                                  &e->execution,
                                                                  &result->implementation));
                require(result->implementation.object && result->implementation.destroy &&
                            result->implementation.workspace &&
                            result->implementation.destroy_workspace &&
                            result->implementation.evaluate,
                        "Incomplete strain reduction implementation");
                *out = result.release();
            });
    }
    void      ew_reciprocal_strain_destroy(ew_reciprocal_strain* p) { delete p; }
    ew_status ew_reciprocal_strain_workspace_create(const ew_reciprocal_strain*      p,
                                                    const ew_executor*               e,
                                                    ew_reciprocal_strain_workspace** out)
    {
        if (out) *out = nullptr;
        return bridge::protect(
            [&]
            {
                require(p && e && out, "Null strain workspace argument");
                auto work      = std::make_unique<ew_reciprocal_strain_workspace>();
                work->identity = p->identity;
                work->kernel   = p->kernel;
                work->destroy  = p->implementation.destroy_workspace;
                bridge::check(p->implementation.workspace(
                    p->implementation.object, &e->execution, &work->state));
                *out = work.release();
            });
    }
    void ew_reciprocal_strain_workspace_destroy(ew_reciprocal_strain_workspace* w) { delete w; }
    ew_status ew_reciprocal_strain_evaluate(const ew_reciprocal_strain*     p,
                                            const ew_plan*                  source,
                                            const ew_workspace*             sw,
                                            const ew_plan*                  target,
                                            const ew_workspace*             tw,
                                            const ew_tensor_view*           output,
                                            ew_reciprocal_strain_workspace* work,
                                            const ew_executor*              e)
    {
        return bridge::protect(
            [&]
            {
                require(p && source && sw && target && tw && output && work && e,
                        "Null strain evaluation argument");
                require(work->identity == p->identity,
                        "Strain workspace belongs to another preparation");
                const auto           scalar = p->kernel->implementation.info.scalar_type;
                const std::ptrdiff_t bytes  = scalar == EW_FLOAT32 ? sizeof(float) : sizeof(double);
                require(output->scalar_type == scalar && output->rank == 2 && output->shape &&
                            output->strides && output->shape[0] == 3 && output->shape[1] == 3 &&
                            output->strides[0] == 3 * bytes && output->strides[1] == bytes &&
                            output->data &&
                            reinterpret_cast<std::uintptr_t>(output->data) % bytes == 0,
                        "Strain output must be a contiguous 3 by 3 tensor in the kernel precision");
                require(e->execution.backend == EW_OPENMP
                            ? output->memory_space == EW_HOST_MEMORY
                            : (output->memory_space == EW_DEVICE_MEMORY &&
                               output->device_id == e->execution.device_id),
                        "Strain output placement mismatch");
                const auto s = source->spectrum(*sw, e->execution);
                const auto t = target->spectrum(*tw, e->execution);
                bridge::check(p->implementation.evaluate(
                    p->implementation.object, &s, &t, output->data, work->state, &e->execution));
            });
    }
    ew_status ew_evaluate(const ew_plan*          p,
                          ew_stage                stage,
                          const ew_tensor_view*   positions,
                          const ew_tensor_view*   sources,
                          const ew_output*        out,
                          size_t                  count,
                          const ew_neighbor_view* n,
                          ew_workspace*           w,
                          const ew_executor*      e,
                          ew_write_mode           write)
    {
        return bridge::protect(
            [&]
            {
                require(p && positions && sources && w && e, "Null evaluation argument");
                require(stage >= EW_COMPLETE && stage <= EW_ZERO_MODE &&
                            (write == EW_OVERWRITE || write == EW_ADD),
                        "Invalid stage/write mode");
                p->evaluate(stage, *positions, *sources, out, count, n, *w, e->execution, write);
            });
    }
}  // extern C
