#pragma once
#include <libewald/c/kernel_abi.h>

#include <libewald/ewald/evaluation.hpp>
#ifdef __CUDACC__
#include <libewald/backends/cuda.hpp>
#endif

namespace libewald::detail::c_api
{
template <class R>
constexpr ew_scalar_type precision = (std::same_as<R, float>) ? EW_FLOAT32 : EW_FLOAT64;

class StatusError : public std::runtime_error
{
   public:
    ew_status status;
    StatusError(ew_status code, const char* message) : std::runtime_error(message), status(code) {}
};
template <class F>
ew_status protect(F&& f) noexcept
{
    try
    {
        f();
        return EW_OK;
    }
    catch (const StatusError& e)
    {
        return ew_report_error(e.status, e.what());
    }
    catch (const std::invalid_argument& e)
    {
        return ew_report_error(EW_INVALID_ARGUMENT, e.what());
    }
    catch (const std::exception& e)
    {
        return ew_report_error(EW_FAILURE, e.what());
    }
    catch (...)
    {
        return ew_report_error(EW_FAILURE, "Unknown C++ exception");
    }
}
inline void check(ew_status status)
{
    if (status != EW_OK) throw StatusError(status, ew_last_error());
}
template <class E>
E executor(const ew_execution& e)
{
    if constexpr (std::same_as<E, OpenMPExecutor>)
    {
        if (e.backend != EW_OPENMP) throw std::invalid_argument("Executor backend mismatch");
        return OpenMPExecutor(e.threads);
    }
#ifdef __CUDACC__
    else
    {
        static_assert(std::same_as<E, CudaExecutor>);
        if (e.backend != EW_CUDA) throw std::invalid_argument("Executor backend mismatch");
        return CudaExecutor(e.device_id, static_cast<cudaStream_t>(e.stream));
    }
#endif
}
template <class E>
ew_execution describe(const E& e)
{
    if constexpr (std::same_as<E, OpenMPExecutor>) return {EW_OPENMP, e.concurrency(), -1, nullptr};
#ifdef __CUDACC__
    else
        return {EW_CUDA, 0, e.device(), e.stream()};
#endif
}
template <class R>
PeriodicCell<R> cell(const ew_cell& c)
{
    Tensor<R, 3, 3> a;
    for (std::size_t i = 0; i < 9; ++i)
    {
        a.data()[i] = static_cast<R>(c.lattice[i]);
        if (!std::isfinite(a.data()[i])) throw std::invalid_argument("Nonfinite cell matrix");
    }
    return PeriodicCell<R>(a);
}
template <class R>
ew_cell describe(const PeriodicCell<R>& c)
{
    ew_cell result{};
    for (std::size_t i = 0; i < 9; ++i) result.lattice[i] = c.lattice().data()[i];
    return result;
}
template <class R>
evaluation::GeometryView<R, DynamicBSplineInterpolation<R>> geometry(const ew_kernel_geometry& g)
{
    using V = Tensor<R, 3>;
    static_assert(sizeof(V) == 3 * sizeof(R));
    return {cell<R>(g.cell),
            static_cast<R>(g.real_cutoff),
            {g.grid[0], g.grid[1], g.grid[2]},
            DynamicBSplineInterpolation<R>(g.spline_order),
            {static_cast<const V*>(g.host_wavevectors), g.host_mode_count},
            {static_cast<const R*>(g.host_corrections), g.host_correction_count},
            {static_cast<const V*>(g.wavevectors), g.mode_count},
            {static_cast<const V*>(g.translations), g.translation_count},
            {static_cast<const R*>(g.corrections), g.correction_count}};
}
template <class R>
ew_kernel_geometry describe(const evaluation::GeometryView<R, DynamicBSplineInterpolation<R>>& g)
{
    return {describe(g.cell),
            g.cutoff,
            {g.grid.x, g.grid.y, g.grid.z},
            g.interpolation.order(),
            g.host_wavevectors.data(),
            g.host_wavevectors.size(),
            g.host_corrections.data(),
            g.host_corrections.size(),
            g.wavevectors.data(),
            g.wavevectors.size(),
            g.translations.data(),
            g.translations.size(),
            g.corrections.data(),
            g.corrections.size()};
}
template <class R>
FieldView<R> field(const ew_kernel_field& f)
{
    return FieldView<R>::borrow(
        static_cast<R*>(f.data), f.count, {f.shape, f.rank}, {f.strides, f.rank + 1});
}
template <class R>
ew_kernel_field describe(const FieldView<R>& f)
{
    return {const_cast<std::remove_const_t<R>*>(f.data()),
            f.size(),
            f.shape().size(),
            f.shape().data(),
            f.strides().data()};
}
template <class R>
ComplexView<R> mesh(ew_kernel_mesh m)
{
    return {static_cast<R*>(m.data), m.size};
}
template <class R>
ew_kernel_mesh describe(ComplexView<R> m)
{
    return {m.data(), m.size()};
}
inline EvaluationNeighbors neighbors(const ew_neighbor_view& n)
{
    if (n.kind == EW_ALL_PAIRS) return AllPairsNeighborList(n.particle_count);
    if (n.kind != EW_CSR_NEIGHBORS) throw std::invalid_argument("Invalid neighbor kind");
    return NeighborListView(n.offsets, n.indices, n.particle_count);
}
inline ew_neighbor_view describe(const EvaluationNeighbors& neighbors, const ew_execution& e)
{
    ew_neighbor_view result{};
    result.memory_space = e.backend == EW_CUDA ? EW_DEVICE_MEMORY : EW_HOST_MEMORY;
    result.device_id    = e.device_id;
    std::visit(
        [&](const auto& n)
        {
            result.particle_count = n.particle_count();
            if constexpr (std::same_as<std::remove_cvref_t<decltype(n)>, NeighborListView>)
            {
                result.kind    = EW_CSR_NEIGHBORS;
                result.offsets = n.offsets();
                result.indices = n.indices();
            }
            else
                result.kind = EW_ALL_PAIRS;
        },
        neighbors);
    return result;
}
}  // namespace libewald::detail::c_api
