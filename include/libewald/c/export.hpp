#pragma once
/** @file c/export.hpp
 * @brief Export compiled custom C++ kernels through the C extension ABI.
 * Compile factories with the selected executor's toolchain (nvcc for CUDA).
 * The library owns successful exports and calls their destruction callbacks.
 */
#include <libewald/detail/c_bridge/conversion.hpp>
#include <libewald/detail/c_bridge/reciprocal_strain.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>

#ifndef LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER
// Keep direct inclusion useful outside a CMake-generated build.  The CMake
// value controls how many runtime-selectable bundle instantiations are emitted.
#define LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER 1
#endif

namespace libewald::c_api
{
template <class Executor, class Factory>
ew_status export_kernel(ew_kernel** out, const char* context_schema, Factory&& factory) noexcept;

namespace detail
{
namespace bridge = libewald::detail::c_api;

template <class K, class E>
struct Export
{
    using R         = libewald::detail::kernel_scalar_t<K>;
    using I         = DynamicBSplineInterpolation<R>;
    using Interface = libewald::detail::evaluation::KernelInterface<R, E, I>;
    using Model     = libewald::detail::evaluation::KernelModel<K, E, I>;
    using Scratch   = libewald::detail::evaluation::Scratch<E>;
    using Context   = typename K::zero_mode_context_type;

    static ew_status unsupported_derivative_order() noexcept
    {
        return ew_report_error(EW_UNSUPPORTED,
                               "Requested spatial derivative bundle order is unsupported");
    }

    template <std::size_t Order>
    static ew_status derive_order(const ew_kernel_implementation* implementation,
                                  ew_kernel**                     out) noexcept
    {
        if constexpr (!SpatialDerivativeProvider<K, Order>)
        {
            (void)implementation;
            (void)out;
            return unsupported_derivative_order();
        }
        else
        {
            return bridge::protect(
                [&]
                {
                    const auto* model  = static_cast<const Model*>(implementation->object);
                    const auto  kernel = model->kernel();
                    bridge::check(export_kernel<E>(
                        out,
                        implementation->context_type,
                        [kernel] { return SpatialDerivativeBundle<K, Order>(kernel); }));
                });
        }
    }

    template <std::size_t Order>
    static ew_status derive_dispatch(const ew_kernel_implementation* implementation,
                                     std::size_t                     derivative_order,
                                     ew_kernel**                     out) noexcept
    {
        if (derivative_order == Order) return derive_order<Order>(implementation, out);
        if constexpr (Order > 0)
            return derive_dispatch<Order - 1>(implementation, derivative_order, out);
        else
            return unsupported_derivative_order();
    }

    static ew_status derive(const ew_kernel_implementation* implementation,
                            std::size_t                     derivative_order,
                            ew_kernel**                     out) noexcept
    {
        if (out) *out = nullptr;
        return derive_dispatch<LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER>(
            implementation, derivative_order, out);
    }

    static ew_status mesh_layout(const void*             object,
                                 ew_mesh_differentiation mode,
                                 ew_kernel_mesh_layout*  layout) noexcept
    {
        return bridge::protect(
            [&]
            {
                const auto& model         = *static_cast<const Interface*>(object);
                const auto  method        = bridge::differentiation(mode);
                layout->source_components = model.mesh_source_components(method);
                layout->result_components = model.mesh_result_components(method);
                const auto copy           = [](const std::vector<R>& signature,
                                               void*                 buffer,
                                               std::size_t           capacity,
                                               std::size_t&          size)
                {
                    size = signature.size();
                    if (!buffer && capacity == 0) return;
                    if (!buffer || capacity < size)
                        throw std::invalid_argument("Mesh signature buffer is too small");
                    std::copy(signature.begin(), signature.end(), static_cast<R*>(buffer));
                };
                copy(model.mesh_map_signature(true),
                     layout->source_signature,
                     layout->source_capacity,
                     layout->source_size);
                copy(model.mesh_map_signature(false),
                     layout->result_signature,
                     layout->result_capacity,
                     layout->result_size);
            });
    }

    static ew_status invoke(void* object, ew_kernel_operation operation, ew_kernel_call* a) noexcept
    {
        namespace bridge = libewald::detail::c_api;
        return bridge::protect(
            [&]
            {
                const E e            = bridge::executor<E>(*a->execution);
                auto* implementation = static_cast<Interface*>(a->prepared ? a->prepared : object);
                if (operation == EW_K_VALIDATE)
                {
                    implementation->validate(e);
                    return;
                }
                if (operation == EW_K_VALIDATE_SCRATCH)
                {
                    static_cast<Scratch*>(a->scratch)->validate(e);
                    return;
                }
                const auto g = bridge::geometry<R>(*a->geometry);
                switch (operation)
                {
                    case EW_K_PREPARE:
                        a->result_object = implementation->prepare(g, a->mesh, e).release();
                        break;
                    case EW_K_SCRATCH:
                        a->result_object =
                            implementation->make_scratch(g, a->mesh, a->first, e).release();
                        break;
                    case EW_K_STRUCTURE:
                        a->result_factors =
                            implementation->structure(g,
                                                      bridge::field<const R>(a->positions),
                                                      bridge::field<const R>(a->sources),
                                                      *static_cast<Scratch*>(a->scratch),
                                                      e);
                        break;
                    case EW_K_DIRECT:
                        implementation->direct(g,
                                               bridge::field<const R>(a->positions),
                                               bridge::field<R>(a->output),
                                               a->factors,
                                               *static_cast<Scratch*>(a->scratch),
                                               static_cast<WriteMode>(a->write),
                                               e);
                        break;
                    case EW_K_SCATTER:
                        implementation->scatter(g,
                                                bridge::field<const R>(a->positions),
                                                bridge::field<const R>(a->sources),
                                                bridge::spatial_mesh<R>(a->input_mesh, g),
                                                e);
                        break;
                    case EW_K_MODES:
                        implementation->modes(
                            g, bridge::mesh<R>(a->input_mesh), bridge::mesh<R>(a->output_mesh), e);
                        break;
                    case EW_K_GATHER:
                        implementation->gather(g,
                                               bridge::field<const R>(a->positions),
                                               bridge::field<R>(a->output),
                                               bridge::spatial_mesh<R>(a->output_mesh, g),
                                               static_cast<WriteMode>(a->write),
                                               e);
                        break;
                    case EW_K_LOCAL:
                    {
                        ContextView context;
                        if (a->context)
                            context = ContextView(*static_cast<const Context*>(a->context));
                        implementation->local(g,
                                              bridge::field<const R>(a->positions),
                                              bridge::field<const R>(a->sources),
                                              {bridge::field<R>(a->output), context},
                                              bridge::neighbors(a->neighbors),
                                              static_cast<EwaldStage>(a->stage),
                                              static_cast<WriteMode>(a->write),
                                              e);
                        break;
                    }
                    default:
                        throw std::invalid_argument("Unknown kernel stage operation");
                }
            });
    }
};
}  // namespace detail
/** @brief Export one kernel constructed inside the exception boundary.
 * Example: export_kernel<OpenMPExecutor>(out,"my-context.f64.v1",[&]{return MyKernel(alpha);}).
 * The schema identifies the exact context layout, including precision/version.
 * Factories export whole-stage implementations, never per-pair C callbacks.
 */
template <class Executor, class Factory>
ew_status export_kernel(ew_kernel** out, const char* context_schema, Factory&& factory) noexcept
{
    namespace bridge = libewald::detail::c_api;
    if (out) *out = nullptr;
    return bridge::protect(
        [&]
        {
            using K = std::invoke_result_t<Factory>;
            using X = detail::Export<K, Executor>;
            using C = typename X::Context;
            using R = typename X::R;
            static_assert(std::same_as<R, float> || std::same_as<R, double>,
                          "C exports require float or double");
            static_assert(std::same_as<Executor, OpenMPExecutor>
#ifdef __CUDACC__
                              || std::same_as<Executor, CudaExecutor>
#endif
                          ,
                          "C exports require OpenMPExecutor or CudaExecutor");
            auto                     object = std::make_unique<typename X::Model>(factory());
            ew_kernel_implementation impl{};
            impl.abi_version  = EW_ABI_VERSION;
            impl.struct_size  = sizeof(impl);
            impl.info         = {bridge::precision<R>,
                                 (std::same_as<Executor, OpenMPExecutor>) ? EW_OPENMP : EW_CUDA,
                                 K::source_type::rank,
                                 K::result_type::rank,
                                 K::source_type::extents.data(),
                                 K::result_type::extents.data()};
            impl.context_type = context_schema;
            impl.context_size = sizeof(C);
            impl.context_alignment = alignof(C);
            impl.empty_context     = std::is_empty_v<C> && std::is_default_constructible_v<C>;
            impl.object            = static_cast<typename X::Interface*>(object.get());
            impl.invoke            = &X::invoke;
            impl.mesh_layout       = &X::mesh_layout;
            impl.mesh_weight_min_spline_order = object->minimum_mesh_weight_spline_order();
            impl.destroy_object   = [](void* p) { delete static_cast<typename X::Interface*>(p); };
            impl.destroy_prepared = impl.destroy_object;
            impl.destroy_scratch  = [](void* p) { delete static_cast<typename X::Scratch*>(p); };
            if constexpr (LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER > 0 &&
                          SpatialDerivativeProvider<K, 1>)
                impl.spatial_derivative_bundle = &X::derive;
            if constexpr (StrainKernel<K>)
                impl.reciprocal_strain = [](const void*                      p,
                                            const ew_cell*                   c,
                                            const ew_plan_options*           o,
                                            const ew_tensor_view*            w,
                                            const ew_execution*              e,
                                            ew_kernel_strain_implementation* result) -> ew_status
                {
                    const auto* model = static_cast<const typename X::Model*>(
                        static_cast<const typename X::Interface*>(p));
                    return bridge::ReciprocalStrainExport<K, Executor>::create(
                        model->kernel(), *c, *o, w, *e, result);
                };
            bridge::check(ew_kernel_adopt(&impl, out));
            object.release();
        });
}
/** @brief Export host context data with destruction in its originating module. */
template <class Factory>
ew_status export_context(ew_context** out, const char* context_schema, Factory&& factory) noexcept
{
    namespace bridge = libewald::detail::c_api;
    if (out) *out = nullptr;
    return bridge::protect(
        [&]
        {
            using C   = std::invoke_result_t<Factory>;
            auto data = std::make_unique<C>(factory());
            bridge::check(ew_context_adopt(
                context_schema,
                data.get(),
                sizeof(C),
                [](void* p) { delete static_cast<C*>(p); },
                out));
            data.release();
        });
}
}  // namespace libewald::c_api
