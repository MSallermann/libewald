#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/evaluation.hpp>
#include <libewald/kernels/multipole.hpp>
#include <libewald/particle_mesh.hpp>
#include <libewald/strain.hpp>
#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
#endif
#include "../common/coupled_yukawa_cuda.hpp"
using namespace libewald;
// A borrowed context must reject both mutable and const temporaries.
static_assert(std::is_constructible_v<ContextView, MultipoleZeroModeContext<>&>);
static_assert(std::is_constructible_v<ContextView, const MultipoleZeroModeContext<>&>);
static_assert(!std::is_constructible_v<ContextView, MultipoleZeroModeContext<>&&>);
static_assert(!std::is_constructible_v<ContextView, const MultipoleZeroModeContext<>&&>);

namespace
{
template <class R, class A, class B>
void same(const A& a, const B& b)
{
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < A::tensor_size; ++j)
            REQUIRE(a[i].data()[j] ==
                    Catch::Approx(b[i].data()[j]).margin(std::same_as<R, float> ? 3e-5 : 3e-12));
}
}  // namespace
TEMPLATE_TEST_CASE("Runtime field lists share work and expose additive stages",
                   "[evaluation]",
                   float,
                   double)
{
    using R = TestType;
    OpenMPExecutor  e(2);
    Tensor<R, 3, 3> a;
    for (int i = 0; i < 3; ++i) a(i, i) = R{6};
    a(0, 1) = R{0.3};
    const PeriodicCell<R> cell(a);
    using K = MultipoleKernel<1, 0, MultipoleKernelConvention::physical_field, R>;
    const K                                                                   kernel(R{.8});
    const MultipoleKernel<1, 1, MultipoleKernelConvention::physical_field, R> gradient(R{.8});
    const StrainDerivativeKernel                                              strain(kernel);
    std::vector<FieldKernel<R>> kernels{kernel, gradient};
    kernels.emplace_back(strain);  // Field count selected after the list was constructed.
    TensorField<R, 3>       p(2), s(2), field(2), reference(2), composed(2);
    TensorField<R, 3, 3>    g(2);
    TensorField<R, 3, 3, 3> d(2);
    p(1, 0) = R{1.2};
    p(1, 1) = R{.7};
    s(0, 0) = R{.6};
    s(1, 1) = R{-.3};
    MultipoleZeroModeContext<R> context;
    context.volume                = cell.volume();
    context.external_permittivity = R{1};
    context.total_dipole(0)       = R{.6};
    context.total_dipole(1)       = R{-.3};
    std::array                 outputs{FieldOutput<R>{field.view(), context},
                                       FieldOutput<R>{g.view(), context},
                                       FieldOutput<R>{d.view(), context}};
    const FieldView<const R>   pos(p.view()), src(s.view());
    const AllPairsNeighborList rows(2);
    const EwaldCutoffs<R>      cutoffs{R{3}, R{2}};
    PreparedPlan               plan(cell, cutoffs, kernels, e);
    auto                       work = plan.make_workspace(e);
    EwaldPlan                  typed(cell, kernel, cutoffs, e);
    EwaldWorkspace<K>          scratch(typed.reciprocal_vectors().size(), e);
    evaluate_into(typed, p, s, reference.view(), context, scratch, rows, e);
    plan.evaluate_into(pos, src, outputs, work, rows, e);
    same<R>(field, reference);
    EwaldPlan                                            typed_g(cell, gradient, cutoffs, e);
    EwaldWorkspace<std::remove_cv_t<decltype(gradient)>> scratch_g(
        typed_g.reciprocal_vectors().size(), e);
    TensorField<R, 3, 3> ref_g(2);
    evaluate_into(typed_g, p, s, ref_g.view(), context, scratch_g, rows, e);
    same<R>(g, ref_g);
    EwaldPlan                                          typed_d(cell, strain, cutoffs, e);
    EwaldWorkspace<std::remove_cv_t<decltype(strain)>> scratch_d(
        typed_d.reciprocal_vectors().size(), e);
    TensorField<R, 3, 3, 3> ref_d(2);
    evaluate_into(typed_d, p, s, ref_d.view(), context, scratch_d, rows, e);
    same<R>(d, ref_d);
    outputs[0].field = composed.view();
    plan.evaluate_into(pos, src, outputs, work, rows, e, EwaldStage::real_space);
    for (auto stage : {EwaldStage::reciprocal_space, EwaldStage::self, EwaldStage::zero_mode})
        plan.evaluate_into(pos, src, outputs, work, rows, e, stage, WriteMode::add);
    same<R>(composed, reference);
    same<R>(g, ref_g);
    same<R>(d, ref_d);
    plan.evaluate_into(pos, src, outputs, work, rows, e, EwaldStage::complete, WriteMode::add);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j) reference(i, j) *= R{2};
    same<R>(composed, reference);
    // Validate every context before any output is touched, including later fields.
    int wrong          = 0;
    outputs[2].context = wrong;
    composed(0, 0)     = R{123};
    REQUIRE_THROWS_AS(plan.evaluate_into(pos, src, outputs, work, rows, e), std::invalid_argument);
    REQUIRE(composed(0, 0) == R{123});
    outputs[2].context = context;
    plan.update_cell(cell, e);
    REQUIRE_THROWS_AS(plan.evaluate_into(pos, src, outputs, work, rows, e), std::invalid_argument);
    work = plan.make_workspace(e);
    plan.evaluate_into(pos, src, outputs, work, rows, e);
#ifdef LIBEWALD_HAS_FFTW
    PreparedPlan mesh(cell,
                      ParticleMeshParameters<R>{{12, 12, 12}, R{2}, R{3}},
                      kernels,
                      FftwBackend<R>(2),
                      DynamicBSplineInterpolation<R>(4),
                      e);
    auto         mw = mesh.make_workspace(e);
    mesh.evaluate_into(pos, src, outputs, mw, rows, e);
    ParticleMeshPlan      typed_mesh(cell,
                                     kernel,
                                     ParticleMeshParameters<R>{{12, 12, 12}, R{2}, R{3}},
                                     FftwBackend<R>(2),
                                     BSplineMeshInterpolation<4, R>{},
                                     e);
    ParticleMeshWorkspace tw(typed_mesh, e);
    evaluate_into(typed_mesh, p, s, reference.view(), context, tw, rows, e);
    same<R>(composed, reference);
    mesh.evaluate_into(pos, src, outputs, mw, rows, e, EwaldStage::real_space);
    for (auto stage : {EwaldStage::reciprocal_space, EwaldStage::self, EwaldStage::zero_mode})
        mesh.evaluate_into(pos, src, outputs, mw, rows, e, stage, WriteMode::add);
    same<R>(composed, reference);
#endif
}
TEMPLATE_TEST_CASE("Custom packed kernels use the same runtime evaluator",
                   "[evaluation]",
                   float,
                   double)
{
    using R = TestType;
    using K = test_support::CoupledYukawa<R>;
    OpenMPExecutor  e(2);
    Tensor<R, 3, 3> a;
    for (int i = 0; i < 3; ++i) a(i, i) = R{6};
    PeriodicCell<R>   cell(a);
    TensorField<R, 3> p(2);
    p(1, 0) = R{1};
    TensorField<R, 2> s(2), r(2), ref(2);
    s(0, 0) = R{1};
    s(1, 1) = R{.5};
    K                                  k;
    typename K::zero_mode_context_type c{{}, cell.volume()};
    c.total(0) = R{1};
    c.total(1) = R{.5};
    std::vector<FieldKernel<R>> kernels{k, k};
    PreparedPlan                plan(cell, EwaldCutoffs<R>{R{3}, R{2}}, kernels, e);
    auto                        work = plan.make_workspace(e);
    TensorField<R, 2>           second(2);
    std::array                  out{FieldOutput<R>{r.view(), c}, FieldOutput<R>{second.view(), c}};
    plan.evaluate_into(p.view(), s.view(), out, work, AllPairsNeighborList(2), e);
    EwaldPlan         typed(cell, k, EwaldCutoffs<R>{R{3}, R{2}}, e);
    EwaldWorkspace<K> scratch(typed.reciprocal_vectors().size(), e);
    evaluate_into(typed, p, s, ref.view(), c, scratch, AllPairsNeighborList(2), e);
    same<R>(r, ref);
    same<R>(second, ref);
}
