#include <cstring>
#include <libewald/c_api/export.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/yukawa.hpp>
#include <limits>

#include "handles.hpp"
#include "kernels.hpp"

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
const char* multipole_schema()
{
    return (std::same_as<R, float>) ? "libewald.multipole.f32.v1" : "libewald.multipole.f64.v1";
}
template <class R>
const char* yukawa_schema()
{
    return (std::same_as<R, float>) ? "libewald.yukawa.f32.v1" : "libewald.yukawa.f64.v1";
}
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
template <class C>
C& context_object(ew_context* c)
{
    require(c->size == sizeof(C) && reinterpret_cast<std::uintptr_t>(c->data) % alignof(C) == 0,
            "Context layout mismatch");
    return *static_cast<C*>(c->data);
}
template <class R>
auto multipole_context(const double* d, double v, double permittivity)
{
    require(d, "Null total dipole");
    libewald::MultipoleZeroModeContext<R> c;
    c.volume = positive<R>(v);
    require(permittivity >= 1, "External permittivity must be at least one");
    c.external_permittivity = static_cast<R>(permittivity);
    for (std::size_t i = 0; i < 3; ++i)
    {
        c.total_dipole(i) = static_cast<R>(d[i]);
        require(std::isfinite(c.total_dipole(i)), "Nonfinite total dipole");
    }
    return c;
}
template <class R>
auto yukawa_context(double total, double volume)
{
    typename libewald::YukawaChargeKernel<R>::zero_mode_context_type c;
    c.total_charge = static_cast<R>(total);
    c.volume       = positive<R>(volume);
    require(std::isfinite(c.total_charge), "Nonfinite total source");
    return c;
}
ew_status kernel(unsigned       kind,
                 double         alpha,
                 double         kappa,
                 unsigned       order,
                 unsigned       derivative,
                 ew_scalar_type p,
                 ew_backend     b,
                 unsigned       flags,
                 ew_kernel**    out)
{
    if (out) *out = nullptr;
    return bridge::protect(
        [&]
        {
            require(out, "Null output handle");
            precision(p);
            backend(b);
            require((flags & ~(EW_KERNEL_STRAIN | EW_KERNEL_RAW_DERIVATIVE)) == 0,
                    "Unknown kernel flags");
            require((kind == bridge::cartesian_multipole_kind ||
                     kind == bridge::symmetric_multipole_kind ||
                     kind == bridge::tesseral_multipole_kind) ||
                        !(flags & EW_KERNEL_RAW_DERIVATIVE),
                    "Raw derivative convention applies only to multipoles");
            positive(alpha, p);
            if (kind == bridge::yukawa_kind) positive(kappa, p);
            const unsigned maximum_order = kind == bridge::cartesian_multipole_kind ? 2U : 4U;
            require(kind == bridge::coulomb_kind || kind == bridge::yukawa_kind ||
                        (order <= maximum_order && derivative <= 1),
                    "Unsupported multipole order");
            if (b == EW_OPENMP)
                bridge::check(cpu_kernel(kind, alpha, kappa, order, derivative, p, flags, out));
#ifdef LIBEWALD_C_API_CUDA
            else
                bridge::check(cuda_kernel(kind, alpha, kappa, order, derivative, p, flags, out));
#else
            else
                throw bridge::StatusError(EW_UNSUPPORTED, "CUDA is unavailable in this build");
#endif
        });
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
    ew_status ew_cartesian_multipole_kernel_create(double         a,
                                                   unsigned       m,
                                                   unsigned       d,
                                                   ew_scalar_type p,
                                                   ew_backend     b,
                                                   unsigned       flags,
                                                   ew_kernel**    out)
    {
        return kernel(bridge::cartesian_multipole_kind, a, 0, m, d, p, b, flags, out);
    }
    ew_status ew_symmetric_multipole_kernel_create(double         a,
                                                   unsigned       m,
                                                   unsigned       d,
                                                   ew_scalar_type p,
                                                   ew_backend     b,
                                                   unsigned       flags,
                                                   ew_kernel**    out)
    {
        return kernel(bridge::symmetric_multipole_kind, a, 0, m, d, p, b, flags, out);
    }
    ew_status ew_tesseral_multipole_kernel_create(double         a,
                                                  unsigned       m,
                                                  unsigned       d,
                                                  ew_scalar_type p,
                                                  ew_backend     b,
                                                  unsigned       flags,
                                                  ew_kernel**    out)
    {
        return kernel(bridge::tesseral_multipole_kind, a, 0, m, d, p, b, flags, out);
    }
    ew_status ew_coulomb_kernel_create(
        double a, ew_scalar_type p, ew_backend b, unsigned flags, ew_kernel** out)
    {
        return kernel(bridge::coulomb_kind, a, 0, 0, 0, p, b, flags, out);
    }
    ew_status ew_yukawa_kernel_create(
        double a, double k, ew_scalar_type p, ew_backend b, unsigned flags, ew_kernel** out)
    {
        return kernel(bridge::yukawa_kind, a, k, 0, 0, p, b, flags, out);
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
    ew_status ew_multipole_context_create(
        ew_scalar_type p, const double* d, double v, double eps, ew_context** out)
    {
        if (out) *out = nullptr;
        return bridge::protect(
            [&]
            {
                precision(p);
                if (p == EW_FLOAT32)
                    bridge::check(libewald::c_api::export_context(
                        out,
                        multipole_schema<float>(),
                        [&] { return multipole_context<float>(d, v, eps); }));
                else
                    bridge::check(libewald::c_api::export_context(
                        out,
                        multipole_schema<double>(),
                        [&] { return multipole_context<double>(d, v, eps); }));
            });
    }
    ew_status ew_multipole_context_update(ew_context* c, const double* d, double v, double eps)
    {
        return bridge::protect(
            [&]
            {
                require(c, "Null context");
                if (c->schema == multipole_schema<float>())
                    context_object<libewald::MultipoleZeroModeContext<float>>(c) =
                        multipole_context<float>(d, v, eps);
                else
                {
                    require(c->schema == multipole_schema<double>(), "Wrong context schema");
                    context_object<libewald::MultipoleZeroModeContext<double>>(c) =
                        multipole_context<double>(d, v, eps);
                }
            });
    }
    ew_status ew_yukawa_context_create(ew_scalar_type p, double total, double v, ew_context** out)
    {
        if (out) *out = nullptr;
        return bridge::protect(
            [&]
            {
                precision(p);
                if (p == EW_FLOAT32)
                    bridge::check(libewald::c_api::export_context(
                        out,
                        yukawa_schema<float>(),
                        [&] { return yukawa_context<float>(total, v); }));
                else
                    bridge::check(libewald::c_api::export_context(
                        out,
                        yukawa_schema<double>(),
                        [&] { return yukawa_context<double>(total, v); }));
            });
    }
    ew_status ew_yukawa_context_update(ew_context* c, double total, double v)
    {
        return bridge::protect(
            [&]
            {
                require(c, "Null context");
                if (c->schema == yukawa_schema<float>())
                    context_object<libewald::YukawaChargeKernel<float>::zero_mode_context_type>(c) =
                        yukawa_context<float>(total, v);
                else
                {
                    require(c->schema == yukawa_schema<double>(), "Wrong context schema");
                    context_object<libewald::YukawaChargeKernel<double>::zero_mode_context_type>(
                        c) = yukawa_context<double>(total, v);
                }
            });
    }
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
                    require(o->spline_order >= 1 && o->spline_order <= 8 &&
                                (e->execution.backend != EW_OPENMP || o->fft_threads > 0),
                            "Invalid spline order or FFT threads");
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
                p->update(*c, e->execution);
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
