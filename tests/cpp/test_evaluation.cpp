#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/strain.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
#endif
#include "../common/coupled_yukawa_cuda.hpp"
using namespace libewald;
// Subsystem names and the established facade must denote the same types. Using
// declarations (rather than wrapper classes) preserve deduction and specialization.
static_assert(std::same_as<OpenMPExecutor, execution::OpenMPExecutor>);
static_assert(std::same_as<SerialExecutor, execution::SerialExecutor>);
static_assert(std::same_as<CoulombPotentialKernel<>, kernels::CoulombPotentialKernel<>>);
static_assert(std::same_as<CartesianMultipoleKernel<1>, kernels::CartesianMultipoleKernel<1>>);
static_assert(std::same_as<GridShape, mesh::GridShape>);
static_assert(std::same_as<DynamicBSplineInterpolation<>, mesh::DynamicBSplineInterpolation<>>);
#ifdef LIBEWALD_HAS_FFTW
static_assert(std::same_as<FftwBackend<>, backends::FftwBackend<>>);
#endif
// A borrowed context must reject both mutable and const temporaries.
static_assert(std::is_constructible_v<ContextView, MultipoleZeroModeContext<>&>);
static_assert(std::is_constructible_v<ContextView, const MultipoleZeroModeContext<>&>);
static_assert(!std::is_constructible_v<ContextView, MultipoleZeroModeContext<>&&>);
static_assert(!std::is_constructible_v<ContextView, const MultipoleZeroModeContext<>&&>);

// The old positional PME cutoffs must fail instead of silently swapping units.
static_assert(!std::is_constructible_v<ParticleMeshParameters<double>, GridShape, double, double>);
static_assert(
    std::is_constructible_v<ParticleMeshParameters<double>, GridShape, EwaldCutoffs<double>>);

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
TEST_CASE("Subsystem types compose with the public prepared-plan facade",
          "[evaluation][namespaces]")
{
    Tensor<double, 3, 3> lattice;
    for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = 6;
    const PeriodicCell              cell(lattice);
    const execution::OpenMPExecutor executor{1};
    // Both names retain class template argument deduction and produce identical
    // concrete kernels, so they can be mixed in one runtime field list.
    const kernels::CoulombPotentialKernel named_kernel{0.8};
    const CoulombPotentialKernel          legacy_kernel{0.8};
    static_assert(std::same_as<decltype(named_kernel), decltype(legacy_kernel)>);
    const std::vector<FieldKernel<>> kernels{named_kernel, legacy_kernel};
    PreparedPlan                     plan(cell, EwaldCutoffs<>{4, 5}, kernels, executor);
    auto                             work = plan.make_workspace(executor);
    TensorField<double, 3>           positions(2);
    positions(1, 0) = 1.5;
    TensorField<double> charges(2), named(2), legacy(2);
    charges(0) = 1;
    charges(1) = -1;
    const std::array outputs{FieldOutput<double>{named.view()}, FieldOutput<double>{legacy.view()}};
    plan.evaluate_into(
        positions.view(), charges.view(), outputs, work, AllPairsNeighborList(2), executor);
    REQUIRE(std::isfinite(named(0)));
    REQUIRE(named(0) == legacy(0));
    REQUIRE(named(1) == legacy(1));
    REQUIRE(named(0) == Catch::Approx(-named(1)));
}

TEST_CASE("Field kernels report mesh interpolation requirements before preparation", "[evaluation]")
{
    const FieldKernel<double> scalar{CoulombPotentialKernel<double>(.7)};
    REQUIRE(scalar.minimum_spline_order(MeshDifferentiation::spectral) == 1);
    REQUIRE(scalar.minimum_spline_order(MeshDifferentiation::mesh_weights) == 0);
    const FieldKernel<double> multipole{CartesianMultipoleKernel<1, 2>(.7)};
    REQUIRE(multipole.minimum_spline_order(MeshDifferentiation::spectral) == 1);
    REQUIRE(multipole.minimum_spline_order(MeshDifferentiation::mesh_weights) == 4);
    REQUIRE_THROWS_AS(multipole.minimum_spline_order(static_cast<MeshDifferentiation>(99)),
                      std::invalid_argument);
}

TEST_CASE("Host preparation propagates worker errors", "[evaluation]")
{
    const OpenMPExecutor executor(2);
    REQUIRE_THROWS_AS(libewald::mesh::prepare_modes(8,
                                                    executor,
                                                    [](std::size_t index)
                                                    {
                                                        if (index == 3)
                                                            throw std::invalid_argument(
                                                                "Invalid custom operator");
                                                    }),
                      std::invalid_argument);
}

TEST_CASE("Mesh windows survive cell changes while cutoff modes change", "[evaluation]")
{
    struct CountedInterpolation : DynamicBSplineInterpolation<double>
    {
        std::atomic<std::size_t>* calls;
        explicit CountedInterpolation(std::atomic<std::size_t>& counter) : calls(&counter) {}
        double fourier_window(GridFrequency frequency, GridShape grid) const
        {
            calls->fetch_add(1);
            return DynamicBSplineInterpolation<double>::fourier_window(frequency, grid);
        }
    };
    std::atomic<std::size_t>   calls{0};
    const CountedInterpolation interpolation(calls);
    const OpenMPExecutor       executor(2);
    const GridShape            grid{12, 12, 12};
    Tensor<double, 3, 3>       lattice{};
    for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = 6;
    using Geometry = libewald::evaluation::Geometry<double, OpenMPExecutor, CountedInterpolation>;
    const Geometry original(
        PeriodicCell<double>(lattice), {3, 2}, grid, interpolation, true, executor);
    REQUIRE(calls == grid.point_count());
    for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = 12;
    const PeriodicCell<double> changed_cell(lattice);
    const Geometry             changed(
        changed_cell, {3, 2}, grid, interpolation, true, executor, original.window);
    REQUIRE(calls == grid.point_count());
    std::size_t old_active = 0, new_active = 0;
    for (std::size_t index = 0; index < grid.point_count(); ++index)
    {
        const auto frequency = libewald::mesh::grid_frequency(
            grid, index / (grid.y * grid.z), (index / grid.z) % grid.y, index % grid.z);
        const auto wavevector = libewald::detail::integer_combination(
            changed_cell.reciprocal_lattice(), frequency.x, frequency.y, frequency.z);
        const bool active = index != 0 && libewald::detail::squared_norm(wavevector) <= 4;
        old_active += original.host_c[index] != 0;
        new_active += changed.host_c[index] != 0;
        if (active)
        {
            const auto window =
                DynamicBSplineInterpolation<double>(4).fourier_window(frequency, grid);
            REQUIRE(changed.host_c[index] == Catch::Approx(1 / (window * window)));
            for (std::size_t axis = 0; axis < 3; ++axis)
                REQUIRE(changed.host_k[index](axis) == Catch::Approx(wavevector(axis)));
        }
        else
            REQUIRE(changed.host_c[index] == 0);
    }
    REQUIRE(new_active > old_active);
}

TEST_CASE("Cached invalid mesh windows are rejected only when active", "[evaluation]")
{
    struct Window
    {
        double fourier_window(GridFrequency frequency, GridShape) const
        {
            return frequency.x == 3 ? 0 : 1;
        }
    };
    const OpenMPExecutor                                     executor(2);
    const GridShape                                          grid{12, 12, 12};
    const libewald::mesh::MeshWindow<double, OpenMPExecutor> window(grid, Window{}, executor);
    Tensor<double, 3, 3>                                     lattice{};
    for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = 6;
    const auto visitor = [](std::size_t, const auto&) {};
    REQUIRE_NOTHROW(libewald::mesh::prepare_mesh_modes(
        PeriodicCell<double>(lattice), grid, 2.0, window, executor, visitor));
    for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = 12;
    REQUIRE_THROWS_AS(libewald::mesh::prepare_mesh_modes(
                          PeriodicCell<double>(lattice), grid, 2.0, window, executor, visitor),
                      std::invalid_argument);
}

TEST_CASE("Runtime field lists share work and expose additive stages", "[evaluation]")
{
    using R = double;
    OpenMPExecutor  e(2);
    Tensor<R, 3, 3> a;
    for (int i = 0; i < 3; ++i) a(i, i) = R{6};
    a(0, 1) = R{0.3};
    const PeriodicCell<R> cell(a);
    using K = CartesianMultipoleKernel<1, 1, R>;
    const K                                 kernel(R{.8});
    const CartesianMultipoleKernel<1, 2, R> gradient(R{.8});
    const StrainDerivativeKernel            strain(kernel);
    std::vector<FieldKernel<R>>             kernels{kernel, gradient};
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
    plan.evaluate_into(pos, src, outputs, work, rows, e);
    reference        = field;
    outputs[0].field = composed.view();
    plan.evaluate_into(pos, src, outputs, work, rows, e, EwaldStage::real_space);
    for (auto stage : {EwaldStage::reciprocal_space, EwaldStage::self, EwaldStage::zero_mode})
        plan.evaluate_into(pos, src, outputs, work, rows, e, stage, WriteMode::add);
    same<R>(composed, reference);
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
                      ParticleMeshParameters<R>{{12, 12, 12}, {R{3}, R{2}}},
                      kernels,
                      FftwBackend<R>(2),
                      DynamicBSplineInterpolation<R>(4),
                      e);
    auto         mw = mesh.make_workspace(e);
    mesh.evaluate_into(pos, src, outputs, mw, rows, e);
    auto        stale_workspace  = mesh.make_workspace(e);
    const auto* spectrum_storage = mesh.source_spectrum(mw).coefficients.data();
    a(0, 0) *= R{1.03};
    a(1, 1) *= R{0.98};
    const PeriodicCell<R> changed_cell(a);
    context.volume = changed_cell.volume();
    mesh.update_cell(changed_cell, mw, e);
    REQUIRE_THROWS_AS(mesh.source_spectrum(mw), std::invalid_argument);
    REQUIRE_THROWS_AS(mesh.evaluate_into(pos, src, outputs, stale_workspace, rows, e),
                      std::invalid_argument);
    mesh.evaluate_into(pos, src, outputs, mw, rows, e);
    REQUIRE(mesh.source_spectrum(mw).coefficients.data() == spectrum_storage);
    reference                               = composed;
    const auto           reference_gradient = g;
    const auto           reference_strain   = d;
    const OpenMPExecutor serial_preparation(1);
    PreparedPlan         fresh(changed_cell,
                               ParticleMeshParameters<R>{{12, 12, 12}, {R{3}, R{2}}},
                               kernels,
                               FftwBackend<R>(2),
                               DynamicBSplineInterpolation<R>(4),
                               serial_preparation);
    auto                 fresh_workspace = fresh.make_workspace(e);
    fresh.evaluate_into(pos, src, outputs, fresh_workspace, rows, e);
    same<R>(composed, reference);
    same<R>(g, reference_gradient);
    same<R>(d, reference_strain);
    mesh.evaluate_into(pos, src, outputs, mw, rows, e, EwaldStage::real_space);
    for (auto stage : {EwaldStage::reciprocal_space, EwaldStage::self, EwaldStage::zero_mode})
        mesh.evaluate_into(pos, src, outputs, mw, rows, e, stage, WriteMode::add);
#endif
}
TEST_CASE("Custom packed kernels use the same runtime evaluator", "[evaluation]")
{
    using R = double;
    using K = test_support::CoupledYukawa<R>;
    OpenMPExecutor  e(2);
    Tensor<R, 3, 3> a;
    for (int i = 0; i < 3; ++i) a(i, i) = R{6};
    PeriodicCell<R>   cell(a);
    TensorField<R, 3> p(2);
    p(1, 0) = R{1};
    TensorField<R, 2> s(2), r(2);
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
    // Two entries with the same kernel are evaluated in one runtime-sized
    // batch, exercising shared structure-factor work without a typed wrapper.
    same<R>(r, second);
}

TEST_CASE("Operator-free kernels apply a full-rank complex Fourier map to strided sources",
          "[evaluation][kernel]")
{
    using Kernel = test_support::CoupledYukawa<double>;
    static_assert(EwaldKernel<Kernel>);
    static_assert(!std::default_initializable<Kernel::PreparedReciprocal>);
    const Kernel            kernel;
    Kernel::coordinate_type k;
    k(0)                = 0.6;
    k(1)                = -0.3;
    k(2)                = 0.2;
    const auto prepared = kernel.prepare_reciprocal_space(k);
    // Coupling matrix [[2, .4], [.4, 1]] has determinant 1.84, not zero.
    const auto& a = prepared.map.real;
    REQUIRE(a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0) > 0);
    double                      real_storage[] = {1, 999, 2, 999};
    double                      imag_storage[] = {-3, 999, 4, 999};
    TensorView<const double, 2> sr(real_storage, {2}), si(imag_storage, {2});
    const auto                  value  = prepared.apply(sr, si);
    const double                radial = kernel.radial.prepare_reciprocal_space(k).real();
    // C*sr = (2.8, 2.4), C*si = (-4.4, 2.8), imaginary coefficient = .18*C.
    REQUIRE(value.real(0) == Catch::Approx(radial * (2.8 + .18 * 4.4)));
    REQUIRE(value.real(1) == Catch::Approx(radial * (2.4 - .18 * 2.8)));
    REQUIRE(value.imaginary(0) == Catch::Approx(radial * (-4.4 + .18 * 2.8)));
    REQUIRE(value.imaginary(1) == Catch::Approx(radial * (2.8 + .18 * 2.4)));
}
