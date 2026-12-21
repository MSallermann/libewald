// A standalone process keeps allocation instrumentation out of Catch and other tests.
#include <libewald/c/api.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <libewald/c/export.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <new>
#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
#endif
namespace
{
std::atomic<std::size_t> allocations{0};
std::atomic<bool>        recording{false};
void                     record()
{
    if (recording.load(std::memory_order_relaxed))
        allocations.fetch_add(1, std::memory_order_relaxed);
}
void check(ew_status s)
{
    if (s != EW_OK)
    {
        std::fprintf(stderr, "%s\n", ew_last_error());
        std::exit(1);
    }
}
}  // namespace
void* operator new(std::size_t n)
{
    record();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void  operator delete(void* p) noexcept { std::free(p); }
void  operator delete[](void* p) noexcept { std::free(p); }
void  operator delete(void* p, std::size_t) noexcept { std::free(p); }
void  operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a)
{
    record();
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(a), n ? n : 1) == 0) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void  operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void  operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void  operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void  operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

int main()
{
    using namespace libewald;
    OpenMPExecutor       executor(2);
    Tensor<double, 3, 3> a;
    for (int i = 0; i < 3; ++i) a(i, i) = 6;
    PeriodicCell           cell(a);
    TensorField<double, 3> positions(2);
    positions(1, 0) = 1;
    TensorField<double> sources(2), first(2), second(2);
    sources(0) = 1;
    sources(1) = -1;
    const FieldView<const double> p(positions.view()), s(sources.view());
    std::array out{FieldOutput<double>{first.view(), {}}, FieldOutput<double>{second.view(), {}}};
    std::vector<FieldKernel<>> kernels{CoulombPotentialKernel<>(.7), CoulombPotentialKernel<>(.7)};
    const AllPairsNeighborList rows(2);
    const auto                 measure = [&](auto& plan)
    {
        auto work = plan.make_workspace(executor);
        plan.evaluate_into(p, s, out, work, rows, executor);
        recording = true;
        for (int i = 0; i < 5; ++i) plan.evaluate_into(p, s, out, work, rows, executor);
        recording = false;
    };
    PreparedPlan direct(cell, EwaldCutoffs<>{3, 2}, kernels, executor);
    measure(direct);
#ifdef LIBEWALD_HAS_FFTW
    PreparedPlan mesh(cell,
                      ParticleMeshParameters<>{{12, 12, 12}, {3, 2}},
                      kernels,
                      FftwBackend<>(2),
                      DynamicBSplineInterpolation<>(4),
                      executor);
    measure(mesh);
#endif
    ew_executor*  e    = nullptr;
    ew_kernel*    k    = nullptr;
    ew_plan*      plan = nullptr;
    ew_workspace* work = nullptr;
    check(ew_executor_create(EW_OPENMP, 2, -1, nullptr, &e));
    // This scalar multipole declares differential maps as well as spectral stages.
    check(c_api::export_kernel<OpenMPExecutor>(
        &k, "allocation-test.scalar.v1", [] { return SymmetricMultipoleKernel<0, 0>(.7); }));
    ew_context* context = nullptr;
    check(c_api::export_context(&context,
                                "allocation-test.scalar.v1",
                                [] { return MultipoleZeroModeContext<double>{{}, 216}; }));
    const ew_cell        c{{6, 0, 0, 0, 6, 0, 0, 0, 6}};
    ew_plan_options      options{EW_ABI_VERSION, EW_FLOAT64, EW_DIRECT, 3, 2, {12, 12, 12}, 4, 2};
    const size_t         ps[2] = {2, 3}, ss[1] = {2};
    const ptrdiff_t      pt[2] = {24, 8}, st[1] = {8};
    const ew_tensor_view cp{positions.data(), EW_FLOAT64, 2, ps, pt, EW_HOST_MEMORY, -1},
        cs{sources.data(), EW_FLOAT64, 1, ss, st, EW_HOST_MEMORY, -1};
    const ew_output        co{{first.data(), EW_FLOAT64, 1, ss, st, EW_HOST_MEMORY, -1}, context};
    const ew_neighbor_view n{EW_ALL_PAIRS,
                             2,
                             nullptr,
                             0,
                             nullptr,
                             0,
                             nullptr,
                             0,
                             nullptr,
                             0,
                             EW_FLOAT64,
                             EW_HOST_MEMORY,
                             -1};
    for (auto method : {EW_DIRECT, EW_PME})
        for (auto transform : {EW_FFT_COMPLEX, EW_FFT_REAL})
            for (auto differentiation :
                 {EW_DIFFERENTIATION_SPECTRAL, EW_DIFFERENTIATION_MESH_WEIGHTS})
            {
#ifndef LIBEWALD_HAS_FFTW
                if (method == EW_PME) continue;
#endif
                options.method          = method;
                options.transform       = transform;
                options.differentiation = differentiation;
                check(ew_plan_create(&c, &options, &k, 1, e, &plan));
                check(ew_workspace_create(plan, e, &work));
                check(ew_evaluate(plan, EW_COMPLETE, &cp, &cs, &co, 1, &n, work, e, EW_OVERWRITE));
                recording = true;
                for (int i = 0; i < 5; ++i)
                    check(ew_evaluate(
                        plan, EW_COMPLETE, &cp, &cs, &co, 1, &n, work, e, EW_OVERWRITE));
                recording = false;
                ew_workspace_destroy(work);
                ew_plan_destroy(plan);
            }
    ew_kernel_destroy(k);
    ew_context_destroy(context);
    ew_executor_destroy(e);
    if (allocations != 0)
    {
        std::fprintf(stderr, "Repeated evaluation allocated %zu times\n", allocations.load());
        return 1;
    }
    std::puts("C++ and C repeated evaluations use no operator new allocations");
    return 0;
}
