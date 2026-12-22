#pragma once
/** @file reciprocal_strain.hpp
 * @brief Export the native Fourier reduction without particle strain fields.
 */
#include <cmath>
#include <libewald/c/bridge/conversion.hpp>
#include <libewald/ewald/reciprocal_strain.hpp>

namespace libewald::c_api::bridge
{
/** Owns prepared operators; callbacks execute in the exporting module. */
template <StrainKernel K, class E>
struct ReciprocalStrainExport
{
    using R      = libewald::detail::kernel_scalar_t<K>;
    using I      = DynamicBSplineInterpolation<R>;
    using Traits = ReciprocalStrainTraits<K>;
    using Core   = PreparedReciprocalStrain<K, E, I>;
    Core        core;
    std::size_t order;

    static typename Traits::weights_type weights(const ew_tensor_view* v)
    {
        typename Traits::weights_type result{};
        for (std::size_t i = 0; i < result.size; ++i) result.data()[i] = R(1);
        if (!v) return result;
        if (v->scalar_type != precision<R> || v->memory_space != EW_HOST_MEMORY ||
            v->rank != Traits::weights_type::rank || !v->data ||
            (v->rank && (!v->shape || !v->strides)) ||
            reinterpret_cast<std::uintptr_t>(v->data) % alignof(R))
            throw std::invalid_argument("Weights require a host tensor matching the target");
        for (std::size_t d = 0; d < v->rank; ++d)
            if (v->shape[d] != Traits::weights_type::extents[d] ||
                v->strides[d] % static_cast<std::ptrdiff_t>(sizeof(R)))
                throw std::invalid_argument("Weight shape or stride mismatch");
        for (std::size_t i = 0; i < result.size; ++i)
        {
            auto           index  = i;
            std::ptrdiff_t offset = 0;
            for (std::size_t d = v->rank; d-- > 0;)
            {
                offset += static_cast<std::ptrdiff_t>(index % v->shape[d]) * v->strides[d];
                index /= v->shape[d];
            }
            result.data()[i] =
                *reinterpret_cast<const R*>(static_cast<const char*>(v->data) + offset);
            if (!std::isfinite(result.data()[i])) throw std::invalid_argument("Nonfinite weight");
        }
        return result;
    }
    ReciprocalStrainExport(const K&               kernel,
                           const ew_cell&         c,
                           const ew_plan_options& o,
                           const ew_tensor_view*  w,
                           const ew_execution&    x)
        : core(cell<R>(c),
               {{o.grid[0], o.grid[1], o.grid[2]},
                {static_cast<R>(o.real_cutoff), static_cast<R>(o.reciprocal_cutoff)},
                differentiation(o.differentiation)},
               kernel,
               weights(w),
               I(o.spline_order),
               executor<E>(x),
               transform(o.transform)),
          order(o.spline_order)
    {
    }

    MeshSpectrum<R> spectrum(const ew_kernel_spectrum& s, const ew_execution& x) const
    {
        if (s.scalar_type != precision<R> || s.backend != x.backend || s.device_id != x.device_id ||
            s.spline_order != order)
            throw std::invalid_argument("Spectrum precision, placement or interpolation mismatch");
        return {{static_cast<const R*>(s.coefficients.data), s.coefficients.size},
                cell<R>(s.cell),
                {s.grid[0], s.grid[1], s.grid[2]},
                s.components,
                transform(s.transform),
                differentiation(s.differentiation)};
    }
    static ew_status create(const K&                         kernel,
                            const ew_cell&                   c,
                            const ew_plan_options&           o,
                            const ew_tensor_view*            w,
                            const ew_execution&              x,
                            ew_kernel_strain_implementation* out) noexcept
    {
        return protect(
            [&]
            {
                auto result    = std::make_unique<ReciprocalStrainExport>(kernel, c, o, w, x);
                *out           = {};
                out->object    = result.release();
                out->destroy   = [](void* p) { delete static_cast<ReciprocalStrainExport*>(p); };
                out->workspace = [](const void* p, const ew_execution* e, void** work) -> ew_status
                {
                    return protect(
                        [&]
                        {
                            *work = new typename Core::Workspace(
                                static_cast<const ReciprocalStrainExport*>(p)->core.make_workspace(
                                    executor<E>(*e)));
                        });
                };
                out->destroy_workspace = [](void* p)
                { delete static_cast<typename Core::Workspace*>(p); };
                out->evaluate = [](const void*               p,
                                   const ew_kernel_spectrum* s,
                                   const ew_kernel_spectrum* t,
                                   void*                     output,
                                   void*                     work,
                                   const ew_execution*       e) -> ew_status
                {
                    return protect(
                        [&]
                        {
                            const auto& self = *static_cast<const ReciprocalStrainExport*>(p);
                            self.core.evaluate_into(
                                self.spectrum(*s, *e),
                                self.spectrum(*t, *e),
                                static_cast<typename Core::result_type*>(output),
                                *static_cast<typename Core::Workspace*>(work),
                                executor<E>(*e));
                        });
                };
            });
    }
};
}  // namespace libewald::c_api::bridge
