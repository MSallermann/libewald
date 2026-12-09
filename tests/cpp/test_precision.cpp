#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/evaluation.hpp>
#include <libewald/ewald.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/multipole_observables.hpp>
#include <libewald/kernels/yukawa.hpp>
#include <type_traits>
#include <vector>

#include "../common/reciprocal_reference.hpp"

namespace
{
using namespace libewald;

template <class Real>
PeriodicCell<Real> cell_for_precision()
{
    Tensor<Real, 3, 3> lattice;
    lattice(0, 0) = Real{6};
    lattice(1, 1) = Real{6.5};
    lattice(2, 2) = Real{7};
    lattice(0, 1) = Real{0.25};
    lattice(1, 2) = Real{0.5};
    return PeriodicCell<Real>(lattice);
}

// Return both the field and all nine responses in a common comparison type.
// This conversion occurs only after evaluation, outside the production path.
template <class Kernel>
std::vector<double> evaluate_precision(const Kernel& kernel, bool mesh)
{
    using Real   = typename Kernel::coordinate_type::value_type;
    using Strain = StrainDerivativeKernel<Kernel>;
    static_assert(std::same_as<typename Kernel::source_type::value_type, Real>);
    static_assert(std::same_as<typename Strain::result_type::value_type, Real>);
    const auto           cell = cell_for_precision<Real>();
    TensorField<Real, 3> positions(3);
    for (std::size_t i = 0; i < 3; ++i)
    {
        positions(i, 0) = Real{0.25} + static_cast<Real>(i);
        positions(i, 1) = Real{0.5} + Real{0.25} * static_cast<Real>(i);
        positions(i, 2) = Real{0.75} - Real{0.125} * static_cast<Real>(i);
    }
    detail::field_for_tensor_t<typename Kernel::source_type> sources(3);
    for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
    {
        sources[0].data()[c] = Real{0.5} + Real{0.0625} * static_cast<Real>(c);
        sources[1].data()[c] = -Real{0.25};
        sources[2].data()[c] = Real{0.125};
    }
    if constexpr (Kernel::source_type::rank == 0 &&
                  !requires(typename Kernel::zero_mode_context_type c) { c.total_charge; })
        sources[2]() = -sources[0]() - sources[1]();
    typename Kernel::zero_mode_context_type context;
    if constexpr (requires { context.volume; }) context.volume = cell.volume();
    if constexpr (requires { context.total_charge; })
        for (std::size_t i = 0; i < 3; ++i) context.total_charge += sources[i]();
    if constexpr (requires { context.total_dipole; })
    {
        context.external_permittivity = Real{1};
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t c = 0; c < 3; ++c)
            {
                if constexpr (Kernel::multipole_order == 0)
                    context.total_dipole(c) += sources[i]() * positions(i, c);
                else if constexpr (Kernel::multipole_order == 1)
                    context.total_dipole(c) += sources[i](c);
            }
    }
    const OpenMPExecutor     executor(2);
    VerletNeighborList<Real> neighbors;
    neighbors.rebuild(cell, positions, Real{3.25}, Real{0.5}, executor);
    REQUIRE_FALSE(neighbors.needs_rebuild(cell, positions, Real{3.25}, executor));
    const Strain                                             strain(kernel);
    detail::field_for_tensor_t<typename Kernel::result_type> field(3), single(3);
    detail::field_for_tensor_t<typename Strain::result_type> response(3);
    if (!mesh)
    {
        const EwaldCutoffs<Real> cutoffs{Real{3.25}, Real{2.25}};
        EwaldPlan                plan(cell, kernel, cutoffs, executor);
        EwaldPlan                strain_plan(cell, strain, cutoffs, executor);
        EwaldWorkspace<Kernel>   workspace(plan.reciprocal_vectors().size(), executor);
        EwaldWorkspace<Strain> strain_workspace(strain_plan.reciprocal_vectors().size(), executor);
        evaluate_into(
            plan, positions, sources, field.view(), context, workspace, neighbors, executor);
        // Reuse storage and rebuild cached geometry without changing precision.
        plan.update_cell(cell, executor);
        evaluate_into(
            plan, positions, sources, single.view(), context, workspace, neighbors, executor);
        evaluate_into(strain_plan,
                      positions,
                      sources,
                      response.view(),
                      context,
                      strain_workspace,
                      neighbors,
                      executor);
    }
#ifdef LIBEWALD_HAS_FFTW
    else
    {
        using Backend       = FftwBackend<Real>;
        using Interpolation = BSplineMeshInterpolation<4, Real>;
        static_assert(std::same_as<typename Backend::buffer_type::value_type, Real>);
        const ParticleMeshParameters<Real> parameters{{13, 13, 13}, Real{2.25}, Real{3.25}};
        std::vector<libewald::FieldKernel<Real,
                                          libewald::OpenMPExecutor,
                                          std::remove_cvref_t<decltype(Interpolation{})>>>
                               plan_kernels{kernel, strain};
        libewald::PreparedPlan plan(
            cell, parameters, plan_kernels, Backend(2), Interpolation{}, executor);
        auto workspace = plan.make_workspace(executor);
        plan.evaluate_into(positions.view(),
                           sources.view(),
                           std::array{libewald::FieldOutput<Real>{field.view(), context},
                                      libewald::FieldOutput<Real>{response.view(), context}},
                           workspace,
                           neighbors.view(),
                           executor);
        plan.update_cell(cell, executor);
        workspace = plan.make_workspace(executor);
        plan.evaluate_into(positions.view(),
                           sources.view(),
                           std::array{libewald::FieldOutput<Real>{field.view(), context},
                                      libewald::FieldOutput<Real>{response.view(), context}},
                           workspace,
                           neighbors.view(),
                           executor);
        ParticleMeshPlan single_plan(
            cell, kernel, parameters, Backend(2), Interpolation{}, executor);
        ParticleMeshWorkspace single_workspace(single_plan, executor);
        evaluate_into(single_plan,
                      positions,
                      sources,
                      single.view(),
                      context,
                      single_workspace,
                      neighbors,
                      executor);
    }
#endif
    std::vector<double> values;
    for (std::size_t i = 0; i < 3; ++i)
    {
        for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
        {
            REQUIRE(field[i].data()[c] ==
                    Catch::Approx(single[i].data()[c]).margin(2.e-6).epsilon(2.e-6));
            values.push_back(field[i].data()[c]);
        }
        for (std::size_t c = 0; c < Strain::result_type::size; ++c)
            values.push_back(response[i].data()[c]);
    }
    return values;
}

template <class FloatKernel, class DoubleKernel>
void compare_precision(const FloatKernel& single, const DoubleKernel& twice)
{
    for (const bool mesh : {false, true})
    {
#ifndef LIBEWALD_HAS_FFTW
        if (mesh) continue;
#endif
        CAPTURE(mesh);
        const auto actual    = evaluate_precision(single, mesh);
        const auto reference = evaluate_precision(twice, mesh);
        REQUIRE(actual.size() == reference.size());
        for (std::size_t c = 0; c < actual.size(); ++c)
        {
            CAPTURE(c);
            REQUIRE(actual[c] == Catch::Approx(reference[c]).margin(2.e-5).epsilon(1.e-4));
        }
    }
}
}  // namespace

TEST_CASE("Single precision fields and strain responses match double precision", "[precision]")
{
    using namespace libewald;
    SECTION("Coulomb potential")
    {
        compare_precision(CoulombPotentialKernel<float>(0.75f),
                          CoulombPotentialKernel<double>(0.75));
    }
    SECTION("Yukawa potential with a nonzero zero mode")
    {
        compare_precision(YukawaChargeKernel<float>(0.75f, 0.5f),
                          YukawaChargeKernel<double>(0.75, 0.5));
    }
    SECTION("Charge field: imaginary reciprocal operator")
    {
        compare_precision(
            CartesianMultipoleKernel<0, 0, MultipoleKernelConvention::physical_field, float>(0.75f),
            CartesianMultipoleKernel<0, 0>(0.75));
    }
    SECTION("Dipole field: real reciprocal operator")
    {
        compare_precision(
            CartesianMultipoleKernel<1, 0, MultipoleKernelConvention::physical_field, float>(0.75f),
            CartesianMultipoleKernel<1, 0>(0.75));
    }
    SECTION("Dipole spatial derivative")
    {
        compare_precision(
            CartesianMultipoleKernel<1, 1, MultipoleKernelConvention::physical_field, float>(0.75f),
            CartesianMultipoleKernel<1, 1>(0.75));
    }
    SECTION("Quadrupole spatial derivative")
    {
        compare_precision(
            CartesianMultipoleKernel<2, 1, MultipoleKernelConvention::raw_derivative, float>(0.75f),
            CartesianMultipoleKernel<2, 1, MultipoleKernelConvention::raw_derivative>(0.75));
    }
}

TEST_CASE("Float Yukawa keeps a representable screened tail", "[precision]")
{
    libewald::Tensor<float, 3> r;
    r(0) = 8.f;
    libewald::Tensor<double, 3> rd;
    rd(0)               = 8.;
    const auto actual   = libewald::YukawaChargeKernel<float>(1.f, 6.f).real_space(r)();
    const auto expected = libewald::YukawaChargeKernel<double>(1., 6.).real_space(rd)();
    REQUIRE(actual > 0);
    REQUIRE(actual == Catch::Approx(expected).epsilon(2.e-6).scale(0));
}

TEMPLATE_TEST_CASE("Observable contractions preserve scalar precision",
                   "[precision]",
                   float,
                   double)
{
    using Real = TestType;
    libewald::Tensor<Real, 3>    moment, field;
    libewald::Tensor<Real, 3, 3> gradient;
    moment(0)      = Real{2};
    field(0)       = Real{3};
    gradient(0, 1) = Real{4};
    static_assert(std::same_as<decltype(libewald::multipole_energy(moment, field)), Real>);
    static_assert(std::same_as<decltype(libewald::multipole_force(moment, gradient)),
                               libewald::Tensor<Real, 3>>);
    static_assert(std::same_as<decltype(libewald::charge_energy(Real{2}, Real{3})), Real>);
    REQUIRE(libewald::multipole_energy(moment, field) == Real{-6});
    REQUIRE(libewald::multipole_force(moment, gradient)(1) == Real{8});
    REQUIRE(libewald::multipole_source_gradient(moment, field)(0) == Real{-3});
    REQUIRE(libewald::charge_force(Real{2}, field)(0) == Real{6});
}

#ifdef LIBEWALD_HAS_FFTW
TEMPLATE_TEST_CASE("Typed FFTW complex batches round trip", "[precision][fft]", float, double)
{
    using Real = TestType;
    const libewald::SerialExecutor executor;
    libewald::FftwBackend<Real>    backend(2);
    const libewald::GridShape      shape{3, 4, 5};
    auto forward  = backend.make_plan(shape, 2, libewald::FftDirection::forward, executor);
    auto backward = backend.make_plan(shape, 2, libewald::FftDirection::backward, executor);
    auto buffer   = backend.make_buffer(forward.required_buffer_size(), executor);
    for (std::size_t i = 0; i < buffer.size(); ++i)
    {
        buffer.real(i)      = static_cast<Real>(i % 7) / Real{4};
        buffer.imaginary(i) = -static_cast<Real>(i % 5) / Real{8};
    }
    forward.execute(buffer, {}, executor);
    backward.execute(buffer, {}, executor);
    const double tolerance = std::same_as<Real, float> ? 2.e-6 : 1.e-12;
    for (std::size_t i = 0; i < buffer.size(); ++i)
    {
        REQUIRE(buffer.real(i) / Real{60} ==
                Catch::Approx(static_cast<Real>(i % 7) / Real{4}).margin(tolerance));
        REQUIRE(buffer.imaginary(i) / Real{60} ==
                Catch::Approx(-static_cast<Real>(i % 5) / Real{8}).margin(tolerance));
    }
}
#endif

TEMPLATE_TEST_CASE("Shared reciprocal fields retain the kernel precision",
                   "[precision]",
                   float,
                   double)
{
    using namespace libewald;
    using Real   = TestType;
    using Kernel = CartesianMultipoleKernel<1, 0, MultipoleKernelConvention::physical_field, Real>;
    using Gradient =
        CartesianMultipoleKernel<1, 1, MultipoleKernelConvention::physical_field, Real>;
    const auto                     cell = cell_for_precision<Real>();
    const Kernel                   kernel(Real{0.75});
    const Gradient                 gradient(Real{0.75});
    const StrainDerivativeKernel   strain(kernel);
    std::vector<FieldKernel<Real>> kernels{kernel, gradient, strain};
    PreparedPlan plan(cell, EwaldCutoffs<Real>{Real{1}, Real{2.25}}, kernels, OpenMPExecutor{2});
    auto         workspace = plan.make_workspace(OpenMPExecutor{2});
    TensorField<Real, 3> positions(2), sources(2), field(2);
    positions(0, 0) = Real{-0.25};
    positions(1, 1) = Real{1.25};
    sources(0, 0)   = Real{0.5};
    sources(1, 2)   = Real{-0.25};
    TensorField<Real, 3, 3>    spatial(2);
    TensorField<Real, 3, 3, 3> response(2);
    std::array                 outputs{FieldOutput<Real>{field.view(), {}},
                                       FieldOutput<Real>{spatial.view(), {}},
                                       FieldOutput<Real>{response.view(), {}}};
    plan.evaluate_into(positions.view(),
                       sources.view(),
                       outputs,
                       workspace,
                       AllPairsNeighborList(2),
                       OpenMPExecutor(2),
                       EwaldStage::reciprocal_space);
    const auto compare = [](const auto& actual, const auto& expected)
    {
        using Field = std::remove_cvref_t<decltype(actual)>;
        for (std::size_t i = 0; i < actual.size(); ++i)
            for (std::size_t c = 0; c < Field::tensor_size; ++c)
                REQUIRE(actual[i].data()[c] == Catch::Approx(expected[i].data()[c]).margin(1.e-6));
    };
    compare(field,
            test_support::reciprocal_reference(cell, kernel, positions, sources, Real{2.25}));
    compare(spatial,
            test_support::reciprocal_reference(cell, gradient, positions, sources, Real{2.25}));
    compare(response,
            test_support::reciprocal_reference(cell, strain, positions, sources, Real{2.25}));
}
