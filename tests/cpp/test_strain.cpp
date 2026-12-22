#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/multipole_reciprocal_strain.hpp>
#include <libewald/ewald/reciprocal_strain.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/ewald/strain.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <libewald/kernels/yukawa.hpp>

#include "../../examples/coupled_yukawa.hpp"
#include "../common/kernel_value.hpp"
#include "../common/real_space_reference.hpp"
#include "evaluate_reference.hpp"
#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
#endif

namespace
{
using namespace libewald;
PeriodicCell<> cell_for_strain()
{
    PeriodicCell<>::matrix_type a;
    a(0, 0) = 6.1;
    a(1, 1) = 6.4;
    a(2, 2) = 6.7;
    a(0, 1) = 0.4;
    a(1, 2) = 0.3;
    a(2, 0) = 0.2;
    return PeriodicCell<>(a);
}

template <class Kernel, class Sources>
auto context_for(const Kernel&,
                 const PeriodicCell<>&         cell,
                 const TensorField<double, 3>& positions,
                 const Sources&                sources)
{
    typename Kernel::zero_mode_context_type context;
    if constexpr (requires { context.volume; }) context.volume = cell.volume();
    if constexpr (requires { context.total_charge; })
        for (std::size_t i = 0; i < sources.size(); ++i) context.total_charge += sources[i]();
    if constexpr (requires { context.total_dipole; })
    {
        context.external_permittivity = 1.0;  // Exercise the nonzero boundary response.
        for (std::size_t i = 0; i < sources.size(); ++i)
            for (std::size_t c = 0; c < 3; ++c)
            {
                if constexpr (Kernel::multipole_order == 0)
                    context.total_dipole(c) += sources[i]() * positions(i, c);
                else if constexpr (Kernel::multipole_order == 1)
                    context.total_dipole(c) += sources[i](c);
            }
    }
    if constexpr (requires { context.total_source; })
        for (std::size_t i = 0; i < sources.size(); ++i)
            for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
                context.total_source(c) += sources[i](c);
    return context;
}

template <class Kernel, class Evaluate>
void check_strain(const Kernel& kernel, const Evaluate& evaluate)
{
    const auto             cell = cell_for_strain();
    TensorField<double, 3> positions(3);
    positions(0, 0) = 0.4;
    positions(0, 1) = 0.7;
    positions(0, 2) = 0.2;
    positions(1, 0) = 1.2;
    positions(1, 1) = 0.1;
    positions(1, 2) = 0.8;
    positions(2, 0) = 2.1;
    positions(2, 1) = 1.4;
    positions(2, 2) = 0.3;
    libewald::detail::field_for_tensor_t<typename Kernel::source_type> sources(3);
    for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
    {
        sources[0].data()[c] = 0.7 + 0.03 * static_cast<double>(c);
        sources[1].data()[c] = -0.2 + 0.02 * static_cast<double>(c);
        if constexpr (Kernel::source_type::rank == 0 && !std::same_as<Kernel, YukawaChargeKernel<>>)
            sources[2].data()[c] = -sources[0].data()[c] - sources[1].data()[c];
        else
            sources[2].data()[c] = 0.3 - 0.01 * static_cast<double>(c);
    }
    const auto                   context = context_for(kernel, cell, positions, sources);
    const StrainDerivativeKernel derivative(kernel);
    static_assert(EwaldKernel<decltype(derivative)>);
    const auto       analytical = evaluate(cell, derivative, positions, sources, context);
    constexpr double step       = 2.0e-6;
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = 0; b < 3; ++b)
        {
            CAPTURE(a, b);
            auto plus_lattice = cell.lattice(), minus_lattice = cell.lattice();
            auto plus_positions = positions, minus_positions = positions;
            for (std::size_t c = 0; c < 3; ++c)
            {
                plus_lattice(a, c) += step * cell.lattice()(b, c);
                minus_lattice(a, c) -= step * cell.lattice()(b, c);
            }
            for (std::size_t i = 0; i < positions.size(); ++i)
            {
                plus_positions(i, a) += step * positions(i, b);
                minus_positions(i, a) -= step * positions(i, b);
            }
            const PeriodicCell<> plus_cell(plus_lattice), minus_cell(minus_lattice);
            const auto plus  = evaluate(plus_cell,
                                        kernel,
                                        plus_positions,
                                        sources,
                                        context_for(kernel, plus_cell, plus_positions, sources));
            const auto minus = evaluate(minus_cell,
                                        kernel,
                                        minus_positions,
                                        sources,
                                        context_for(kernel, minus_cell, minus_positions, sources));
            for (std::size_t i = 0; i < positions.size(); ++i)
                for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                {
                    const double fd = (plus[i].data()[c] - minus[i].data()[c]) / (2 * step);
                    REQUIRE(analytical[i].data()[c * 9 + 3 * a + b] ==
                            Catch::Approx(fd).margin(3.0e-7));
                }
        }
}

template <class Evaluate>
void check_builtins(const Evaluate& evaluate)
{
    SECTION("Custom packed operator with two source components")
    {
        check_strain(example::CoupledYukawaKernel(0.7, 0.6), evaluate);
    }
    SECTION("Coulomb potential") { check_strain(CoulombPotentialKernel<>(0.7), evaluate); }
    SECTION("Dipole field") { check_strain(CartesianMultipoleKernel<1, 1>(0.7), evaluate); }
}
}  // namespace

TEST_CASE("Analytical direct field strain matches all nine cell perturbations", "[strain]")
{
    check_builtins(
        [](const auto& cell,
           const auto& kernel,
           const auto& positions,
           const auto& sources,
           const auto& context)
        { return test_support::direct(cell, kernel, positions, sources, {7.2, 2.3}, context); });
}

#ifdef LIBEWALD_HAS_FFTW
TEST_CASE("Analytical PME field strain differentiates the discrete mesh calculation",
          "[strain][particle_mesh]")
{
    check_builtins(
        [](const auto& cell,
           const auto& kernel,
           const auto& positions,
           const auto& sources,
           const auto& context)
        {
            return test_support::mesh(
                cell, kernel, positions, sources, {7.2, 2.3}, {9, 9, 9}, context, FftwBackend<>{});
        });
}
#endif

#ifdef LIBEWALD_HAS_FFTW
namespace
{
struct CountingFftBackend
{
    using buffer_type = libewald::FftwBackend<>::buffer_type;
    struct plan_type
    {
        libewald::FftwBackend<>::plan_type plan;
        int*                               executions;
        auto                               shape() const { return plan.shape(); }
        auto                               batch_size() const { return plan.batch_size(); }
        auto required_buffer_size() const { return plan.required_buffer_size(); }
        auto workspace_size() const { return plan.workspace_size(); }
        template <class E>
        void validate(const E& executor) const
        {
            plan.validate(executor);
        }
        template <class E>
        void execute(buffer_type& buffer, std::span<std::byte> scratch, const E& executor) const
        {
            ++*executions;
            plan.execute(buffer, scratch, executor);
        }
    };
    int*                    forwards;
    int*                    backwards;
    libewald::FftwBackend<> backend;
    template <class E>
    buffer_type make_buffer(std::size_t count, const E& executor) const
    {
        return backend.make_buffer(count, executor);
    }
    template <class E>
    plan_type make_plan(libewald::GridShape    shape,
                        std::size_t            batch,
                        libewald::FftDirection direction,
                        const E&               executor) const
    {
        return {backend.make_plan(shape, batch, direction, executor),
                direction == libewald::FftDirection::forward ? forwards : backwards};
    }
};
}  // namespace

TEST_CASE("Field and strain share the forward FFT and batch the inverse transforms",
          "[strain][particle_mesh]")
{
    using namespace libewald;
    const example::CoupledYukawaKernel kernel(0.7, 0.6);
    const StrainDerivativeKernel       derivative(kernel);
    auto                               cell = cell_for_strain();
    TensorField<double, 3>             positions(2);
    positions(0, 0) = 0.3;
    positions(0, 1) = 0.4;
    positions(1, 0) = 1.1;
    positions(1, 2) = 0.7;
    TensorField<double, 2> sources(2);
    sources(0, 0) = 0.8;
    sources(0, 1) = -0.3;
    sources(1, 0) = -0.4;
    sources(1, 1) = 0.6;
    const OpenMPExecutor           executor(2);
    const AllPairsNeighborList     neighbors(2);
    const ParticleMeshParameters<> parameters{{9, 9, 9}, {7.2, 2.3}};
    int                            forwards = 0, backwards = 0;
    std::vector<
        libewald::FieldKernel<double,
                              libewald::OpenMPExecutor,
                              std::remove_cvref_t<decltype(CubicBSplineMeshInterpolation<>{})>>>
                           plan_kernels{kernel, derivative};
    libewald::PreparedPlan plan(cell,
                                parameters,
                                plan_kernels,
                                CountingFftBackend{&forwards, &backwards, FftwBackend<>{}},
                                CubicBSplineMeshInterpolation<>{},
                                executor);
    auto                   workspace = plan.make_workspace(executor);
    TensorField<double, 2> field(2);
    // Padding between b components tests that the adapter respects result views.
    std::array<double, 72>           storage{};
    TensorFieldView<double, 2, 3, 3> strain(storage.data(), 2, {36, 18, 6, 2});
    for (int repeat = 0; repeat < 2; ++repeat)
    {
        const auto context = context_for(kernel, cell, positions, sources);
        plan.evaluate_into(positions.view(),
                           sources.view(),
                           std::array{libewald::FieldOutput<double>{field.view(), context},
                                      libewald::FieldOutput<double>{strain, context}},
                           workspace,
                           neighbors,
                           executor);
        REQUIRE(forwards == repeat + 1);
        REQUIRE(backwards == repeat + 1);
        const auto reference = test_support::mesh(
            cell, derivative, positions, sources, {7.2, 2.3}, {9, 9, 9}, context, FftwBackend<>{});
        const auto reference_field = test_support::mesh(
            cell, kernel, positions, sources, {7.2, 2.3}, {9, 9, 9}, context, FftwBackend<>{});
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t c = 0; c < 2; ++c)
            {
                REQUIRE(field(i, c) == Catch::Approx(reference_field(i, c)).margin(1.e-12));
                for (std::size_t a = 0; a < 3; ++a)
                    for (std::size_t b = 0; b < 3; ++b)
                        REQUIRE(strain(i, c, a, b) ==
                                Catch::Approx(reference(i, c, a, b)).margin(1.e-12));
            }
        auto lattice = cell.lattice();
        for (std::size_t c = 0; c < 3; ++c) lattice(0, c) += 0.01 * cell.lattice()(1, c);
        for (std::size_t i = 0; i < 2; ++i) positions(i, 0) += 0.01 * positions(i, 1);
        cell = PeriodicCell<>(lattice);
        plan.update_cell(cell, executor);
        workspace = plan.make_workspace(executor);
    }
}
#endif

namespace
{
// Fold target normalization and Cartesian multiplicities into these coefficients.
// This also permits testing mixed source/target ranks without application conventions.
template <class Bundle, std::size_t TargetRank>
struct PairVirial
{
    static constexpr auto components = SymmetricCartesianLayout<TargetRank>::component_count;
    using value_type                 = Tensor<double, 3, 3>;
    TensorFieldView<const double, components> weights;
    TensorFieldView<double, 3, 3>             virials;

    void accumulate(std::size_t target,
                    std::size_t,
                    const Tensor<double, 3>&            r,
                    const typename Bundle::result_type& value,
                    value_type&                         total) const
    {
        Tensor<double, 3> force;
        for (std::size_t c = 0; c < components; ++c)
        {
            const auto indices = multipole::detail::canonical_symmetric_indices<TargetRank>(c);
            SpatialDerivativeIndex counts{};
            for (const auto axis : indices)
            {
                if (axis == 0)
                    ++counts.x;
                else if (axis == 1)
                    ++counts.y;
                else
                    ++counts.z;
            }
            for (std::size_t a = 0; a < 3; ++a)
                force(a) +=
                    weights(target, c) * value(Bundle::result_layout::component_for(a, counts));
        }
        // U = -1/2 sum(target coefficients . field). Full directed rows,
        // with source-to-target images, give W_ij = -dU/depsilon_ji.
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) total(i, j) += 0.5 * r(i) * force(j);
    }
    void store(std::size_t target, const value_type& total) const
    {
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) virials(target, i, j) = total(i, j);
    }
};

// A kernel extension with Stone's real-space difference. Derivative providers
// must retain that difference; the pair observer must see the customized result.
template <std::size_t SourceRank, std::size_t Order = 0>
struct DampedPairKernel : SymmetricMultipoleKernel<SourceRank, Order + 1>
{
    using Base = SymmetricMultipoleKernel<SourceRank, Order + 1>;
    DampedPairKernel() : Base(0.45) {}
    template <std::size_t D>
    using spatial_derivative_kernel = DampedPairKernel<SourceRank, Order + D>;
    template <std::size_t D>
    auto spatial_derivative() const noexcept
    {
        return spatial_derivative_kernel<D>{};
    }
    template <class Source>
    auto evaluate_real_space(const typename Base::coordinate_type& r, const Source& source) const
    {
        auto       value      = Base::evaluate_real_space(r, source);
        const auto correction = Base(0.9).evaluate_real_space(r, source);
        for (std::size_t c = 0; c < value.size; ++c) value.data()[c] -= correction.data()[c];
        return value;
    }

    template <class Source>
    auto evaluate_real_space_strain(const typename Base::coordinate_type& r,
                                    const Source&                         source,
                                    std::size_t                           a,
                                    std::size_t                           b) const noexcept
    {
        auto       value      = Base::evaluate_real_space_strain(r, source, a, b);
        const auto correction = Base(0.9).evaluate_real_space_strain(r, source, a, b);
        for (std::size_t c = 0; c < value.size; ++c) value.data()[c] -= correction.data()[c];
        return value;
    }
};

template <std::size_t TargetRank, class Kernel>
void check_pair_virial(const Kernel& kernel)
{
    using Bundle       = SpatialDerivativeBundle<Kernel, 4>;
    using TargetLayout = SymmetricCartesianLayout<TargetRank>;
    const Bundle         bundle(kernel);
    const auto           cell = cell_for_strain();
    const OpenMPExecutor executor(2);
    constexpr double cutoff = 7.2;  // Includes nonzero self images and multiple images per pair.
    TensorField<double, 3> positions(2);
    positions(0, 0) = 0.2;
    positions(0, 1) = 0.4;
    positions(0, 2) = 0.7;
    positions(1, 0) = 4.9;
    positions(1, 1) = 1.8;
    positions(1, 2) = 2.3;
    libewald::detail::field_for_tensor_t<typename Kernel::source_type> sources(2);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
            sources[i].data()[c] = (i ? -0.3 : 0.4) + 0.01 * c;
    TensorField<double, TargetLayout::component_count> weights(2);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t c = 0; c < TargetLayout::component_count; ++c)
            weights(i, c) = (i ? 0.2 : -0.5) + 0.02 * c;
    TensorField<double, 3, 3>            virials(2);
    const PairVirial<Bundle, TargetRank> observer{weights.view(), virials.view()};
    libewald::detail::field_for_tensor_t<typename Bundle::result_type> fields(2);
    VerletNeighborList<double, OpenMPExecutor>                         neighbors;
    neighbors.rebuild(cell, positions, cutoff, 0.3, executor);
    evaluate_real_space_into(cell,
                             bundle,
                             cutoff,
                             positions,
                             sources,
                             fields.view(),
                             neighbors.view(),
                             executor,
                             observer);
    const auto saved        = fields;
    const auto saved_virial = virials;
    const auto reference    = test_support::real_space_reference(
        cell, bundle, positions, sources, cutoff, AllPairsNeighborList(2));
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t c = 0; c < Bundle::result_type::size; ++c)
            REQUIRE(fields(i, c) == Catch::Approx(reference(i, c)).epsilon(0.0).margin(1.e-13));

    const auto derivative = kernel.template spatial_derivative<TargetRank - 1>();
    const auto strain     = test_support::real_space_reference(cell,
                                                               StrainDerivativeKernel(derivative),
                                                               positions,
                                                               sources,
                                                               cutoff,
                                                               AllPairsNeighborList(2));
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b)
            {
                double expected = 0;
                for (std::size_t c = 0; c < TargetLayout::component_count; ++c)
                    expected += 0.5 * weights(i, c) * strain(i, c, b, a);
                REQUIRE(virials(i, a, b) == Catch::Approx(expected).epsilon(0.0).margin(1.e-12));
            }

    const auto energy = [&](const auto& lattice, const auto& p)
    {
        const auto field = test_support::real_space_reference(
            PeriodicCell<>(lattice), derivative, p, sources, cutoff, AllPairsNeighborList(2));
        double result = 0;
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t c = 0; c < TargetLayout::component_count; ++c)
                result -= 0.5 * weights(i, c) * field(i, c);
        return result;
    };
    // Smaller steps amplify cancellation in the rank-eight interaction energy.
    constexpr double step = 1.e-5;
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = 0; b < 3; ++b)
        {
            auto plus = cell.lattice(), minus = cell.lattice();
            auto pp = positions, pm = positions;
            for (std::size_t c = 0; c < 3; ++c)
            {
                plus(b, c) += step * cell.lattice()(a, c);
                minus(b, c) -= step * cell.lattice()(a, c);
            }
            for (std::size_t i = 0; i < 2; ++i)
            {
                pp(i, b) += step * positions(i, a);
                pm(i, b) -= step * positions(i, a);
            }
            const double fd = -(energy(plus, pp) - energy(minus, pm)) / (2 * step);
            REQUIRE(virials(0, a, b) + virials(1, a, b) ==
                    Catch::Approx(fd).epsilon(0.0).margin(2.e-8));
        }

    // Rewrapping one particle cannot change image-resolved fields or virials.
    for (std::size_t a = 0; a < 3; ++a) positions(1, a) += cell.lattice()(a, 0);
    const auto translations = real_space_lattice_translations(cell, cutoff);
    const auto all_pairs    = AllPairsNeighborList(2).with_translations(
        translations.data(), translations.size(), sizeof(double));
    evaluate_real_space_into(cell,
                             bundle,
                             cutoff,
                             positions,
                             sources,
                             fields.view(),
                             all_pairs,
                             SerialExecutor{},
                             observer,
                             WriteMode::add);
    for (std::size_t i = 0; i < 2; ++i)
    {
        for (std::size_t c = 0; c < Bundle::result_type::size; ++c)
            REQUIRE(fields(i, c) == Catch::Approx(2 * saved(i, c)).epsilon(0.0).margin(1.e-12));
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b)
                REQUIRE(virials(i, a, b) ==
                        Catch::Approx(saved_virial(i, a, b)).epsilon(0.0).margin(1.e-12));
    }
}
}  // namespace

TEST_CASE("Pair virials reuse packed derivatives and preserve image conventions", "[strain][pairs]")
{
    SECTION("Dipoles") { check_pair_virial<1>(SymmetricMultipoleKernel<1, 1>(0.45)); }
    SECTION("Quadrupole source and octupole target")
    {
        check_pair_virial<3>(SymmetricMultipoleKernel<2, 1>(0.45));
    }
    SECTION("Octupole source and quadrupole target")
    {
        check_pair_virial<2>(SymmetricMultipoleKernel<3, 1>(0.45));
    }
    SECTION("Hexadecapoles") { check_pair_virial<4>(SymmetricMultipoleKernel<4, 1>(0.45)); }
    SECTION("Tesseral source") { check_pair_virial<4>(TesseralMultipoleKernel<2, 1>(0.45)); }
    SECTION("Stone damped source") { check_pair_virial<4>(DampedPairKernel<4>{}); }
}

#ifdef LIBEWALD_HAS_FFTW
namespace
{
template <std::size_t SourceRank, std::size_t TargetRank>
void check_fourier_strain()
{
    using namespace libewald;
    using Kernel        = SymmetricMultipoleKernel<SourceRank, TargetRank>;
    using TargetKernel  = SymmetricMultipoleKernel<TargetRank, 1>;
    using Interpolation = BSplineMeshInterpolation<8>;
    using FK            = FieldKernel<double, OpenMPExecutor, Interpolation>;
    const OpenMPExecutor           executor(2);
    const auto                     cell = cell_for_strain();
    const Kernel                   kernel(0.7);
    const StrainDerivativeKernel   derivative(kernel);
    const ParticleMeshParameters<> parameters{{10, 10, 10}, {7.2, 2.3}};
    TensorField<double, 3>         positions(3);
    for (std::size_t p = 0; p < 3; ++p)
        for (std::size_t c = 0; c < 3; ++c) positions(p, c) = 0.3 + 0.41 * p + 0.13 * c;
    libewald::detail::field_for_tensor_t<typename Kernel::source_type> sources(3);
    libewald::detail::field_for_tensor_t<typename Kernel::result_type> targets(3), fields(3);
    libewald::detail::field_for_tensor_t<typename decltype(derivative)::result_type> strains(3);
    for (std::size_t p = 0; p < 3; ++p)
    {
        for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
            sources[p].data()[c] = std::sin(0.4 + p + c);
        for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
            targets[p].data()[c] = std::cos(0.2 + p + c);
    }
    typename Kernel::result_type weights;
    for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
        weights.data()[c] = multipole::detail::symmetric_multiplicity<TargetRank>(c);
    int                      forwards = 0, backwards = 0;
    const CountingFftBackend backend{&forwards, &backwards, FftwBackend<>{}};
    PreparedPlan             plan(
        cell, parameters, std::vector<FK>{kernel, derivative}, backend, Interpolation{}, executor);
    PreparedPlan target_plan(
        cell, parameters, std::vector<FK>{TargetKernel(0.7)}, backend, Interpolation{}, executor);
    auto                      work        = plan.make_workspace(executor);
    auto                      target_work = target_plan.make_workspace(executor);
    const EvaluationNeighbors neighbors{AllPairsNeighborList(3)};
    plan.evaluate_into(
        positions.view(),
        sources.view(),
        std::array{FieldOutput<double>{fields.view()}, FieldOutput<double>{strains.view()}},
        work,
        neighbors,
        executor,
        EwaldStage::reciprocal_space);
    target_plan.assign_source_spectrum(positions.view(), targets.view(), target_work, executor);
    REQUIRE(forwards == 2);
    REQUIRE(backwards == 1);
    PreparedReciprocalStrain<Kernel, OpenMPExecutor, Interpolation> reduction(
        cell, parameters, kernel, weights, Interpolation{}, executor);
    auto                 reduction_work = reduction.make_workspace(executor);
    Tensor<double, 3, 3> result;
    reduction.evaluate_into(plan.source_spectrum(work),
                            target_plan.source_spectrum(target_work),
                            &result,
                            reduction_work,
                            executor);
    REQUIRE(forwards == 2);
    REQUIRE(backwards == 1);
    for (std::size_t ab = 0; ab < 9; ++ab)
    {
        double reference = 0;
        for (std::size_t p = 0; p < 3; ++p)
            for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                reference +=
                    weights.data()[c] * targets[p].data()[c] * strains[p].data()[9 * c + ab];
        REQUIRE(result.data()[ab] == Catch::Approx(reference).epsilon(0).margin(2e-11));
    }
    // Deform the actual discrete calculation, keeping fractional positions and
    // Cartesian moments fixed. This checks all nine index/sign conventions.
    constexpr double step = 2e-6;
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = 0; b < 3; ++b)
        {
            double energies[2]{};
            for (std::size_t sign = 0; sign < 2; ++sign)
            {
                const double h         = sign == 0 ? step : -step;
                auto         lattice   = cell.lattice();
                auto         displaced = positions;
                for (std::size_t c = 0; c < 3; ++c) lattice(a, c) += h * cell.lattice()(b, c);
                for (std::size_t p = 0; p < 3; ++p) displaced(p, a) += h * positions(p, b);
                PreparedPlan perturbed(PeriodicCell<>(lattice),
                                       parameters,
                                       std::vector<FK>{kernel},
                                       FftwBackend<>{},
                                       Interpolation{},
                                       executor);
                auto         pw = perturbed.make_workspace(executor);
                perturbed.evaluate_into(displaced.view(),
                                        sources.view(),
                                        std::array{FieldOutput<double>{fields.view()}},
                                        pw,
                                        neighbors,
                                        executor,
                                        EwaldStage::reciprocal_space);
                for (std::size_t p = 0; p < 3; ++p)
                    for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                        energies[sign] +=
                            weights.data()[c] * targets[p].data()[c] * fields[p].data()[c];
            }
            REQUIRE(
                result(a, b) ==
                Catch::Approx((energies[0] - energies[1]) / (2 * step)).epsilon(0).margin(2e-8));
        }
}
}  // namespace
TEST_CASE("Fourier strain reduction equals adjoint interpolation and discrete cell derivatives",
          "[strain][particle_mesh]")
{
    check_fourier_strain<1, 1>();
    check_fourier_strain<1, 2>();
    check_fourier_strain<2, 1>();
    check_fourier_strain<4, 3>();
    check_fourier_strain<4, 4>();
}

TEST_CASE("Prepared reciprocal strain can reduce a tesseral target spectrum",
          "[strain][particle_mesh][multipole]")
{
    using Kernel        = TesseralReciprocalStrainKernel<2, 3>;
    using TargetKernel  = TesseralMultipoleKernel<3, 1>;
    using Interpolation = BSplineMeshInterpolation<8>;
    using FK            = FieldKernel<double, OpenMPExecutor, Interpolation>;
    const OpenMPExecutor           executor(2);
    const auto                     cell = cell_for_strain();
    const Kernel                   kernel(0.7);
    const StrainDerivativeKernel   derivative(kernel);
    const ParticleMeshParameters<> parameters{{10, 10, 10}, {7.2, 2.3}};
    TensorField<double, 3>         positions(3);
    for (std::size_t p = 0; p < 3; ++p)
        for (std::size_t c = 0; c < 3; ++c) positions(p, c) = 0.3 + 0.41 * p + 0.13 * c;
    libewald::detail::field_for_tensor_t<typename Kernel::source_type> sources(3);
    libewald::detail::field_for_tensor_t<typename ReciprocalStrainTraits<Kernel>::target_type>
                                                                                     targets(3);
    libewald::detail::field_for_tensor_t<typename Kernel::result_type>               fields(3);
    libewald::detail::field_for_tensor_t<typename decltype(derivative)::result_type> strains(3);
    for (std::size_t p = 0; p < 3; ++p)
    {
        for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
            sources[p].data()[c] = std::sin(0.4 + p + c);
        for (std::size_t c = 0; c < targets[p].size; ++c)
            targets[p].data()[c] = std::cos(0.2 + p + c);
    }
    typename ReciprocalStrainTraits<Kernel>::weights_type weights;
    for (std::size_t c = 0; c < weights.size; ++c) weights.data()[c] = 1.0;

    int                forwards = 0, backwards = 0;
    CountingFftBackend backend{&forwards, &backwards, FftwBackend<>{}};
    PreparedPlan       plan(
        cell, parameters, std::vector<FK>{kernel, derivative}, backend, Interpolation{}, executor);
    PreparedPlan target_plan(
        cell, parameters, std::vector<FK>{TargetKernel(0.7)}, backend, Interpolation{}, executor);
    auto                      work        = plan.make_workspace(executor);
    auto                      target_work = target_plan.make_workspace(executor);
    const EvaluationNeighbors neighbors{AllPairsNeighborList(3)};
    plan.evaluate_into(
        positions.view(),
        sources.view(),
        std::array{FieldOutput<double>{fields.view()}, FieldOutput<double>{strains.view()}},
        work,
        neighbors,
        executor,
        EwaldStage::reciprocal_space);
    target_plan.assign_source_spectrum(positions.view(), targets.view(), target_work, executor);

    PreparedReciprocalStrain<Kernel, OpenMPExecutor, Interpolation> reduction(
        cell, parameters, kernel, weights, Interpolation{}, executor);
    auto                 reduction_work = reduction.make_workspace(executor);
    Tensor<double, 3, 3> result;
    reduction.evaluate_into(plan.source_spectrum(work),
                            target_plan.source_spectrum(target_work),
                            &result,
                            reduction_work,
                            executor);

    constexpr auto basis          = multipole::detail::tesseral_basis_coefficients<3, double>();
    constexpr auto multiplicities = multipole::detail::packed_source_multiplicities<3, double>();
    for (std::size_t ab = 0; ab < 9; ++ab)
    {
        double reference = 0;
        for (std::size_t p = 0; p < 3; ++p)
            for (std::size_t packed = 0; packed < multiplicities.size(); ++packed)
                for (std::size_t t = 0; t < targets[p].size; ++t)
                    reference += targets[p].data()[t] * multiplicities[packed] *
                                 basis[packed * targets[p].size + t] *
                                 strains[p].data()[9 * packed + ab];
        REQUIRE(result.data()[ab] == Catch::Approx(reference).epsilon(0).margin(2e-11));
    }
}
#endif

namespace
{
template <class Kernel>
auto reciprocal_operator_reference(const Kernel&                           kernel,
                                   const typename Kernel::coordinate_type& k,
                                   const typename Kernel::source_type&     sr,
                                   const typename Kernel::source_type&     si)
{
    return kernel_test::apply_reference(kernel, kernel_test::reciprocal_space(kernel, k), sr, si);
}
template <class Kernel, std::size_t MaxOrder>
auto reciprocal_operator_reference(const SpatialDerivativeBundle<Kernel, MaxOrder>& bundle,
                                   const typename Kernel::coordinate_type&          k,
                                   const typename Kernel::source_type&              sr,
                                   const typename Kernel::source_type&              si)
{
    using Result = typename SpatialDerivativeBundle<Kernel, MaxOrder>::result_type;
    SplitComplexOperator<Result> result{};
    [&]<std::size_t... Order>(std::index_sequence<Order...>)
    {
        const auto one = [&]<std::size_t D>()
        {
            const auto derivative = [&]
            {
                if constexpr (D == 0)
                    return bundle.kernel();
                else
                    return bundle.kernel().template spatial_derivative<D>();
            }();
            const auto value = reciprocal_operator_reference(derivative, k, sr, si);
            libewald::detail::spatial_derivative::pack_derivative<
                Result,
                MaxOrder,
                D,
                libewald::detail::spatial_derivative::symmetric_rank<Kernel>>(result.real,
                                                                              value.real);
            libewald::detail::spatial_derivative::pack_derivative<
                Result,
                MaxOrder,
                D,
                libewald::detail::spatial_derivative::symmetric_rank<Kernel>>(result.imaginary,
                                                                              value.imaginary);
        };
        (one.template operator()<Order>(), ...);
    }(std::make_index_sequence<MaxOrder + 1>{});
    return result;
}

template <class Kernel>
void check_separable_reciprocal(const Kernel& kernel)
{
    typename Kernel::source_type sr{}, si{};
    typename Kernel::result_type tr{}, ti{};
    for (std::size_t s = 0; s < sr.size; ++s)
    {
        sr.data()[s] = 0.13 + 0.02 * s;
        si.data()[s] = -0.07 + 0.01 * s;
    }
    for (std::size_t c = 0; c < tr.size; ++c)
    {
        tr.data()[c] = -0.2 + 0.03 * c;
        ti.data()[c] = 0.11 - 0.01 * c;
    }
    // Include a coordinate plane: monomial gradients must not divide by k_b.
    for (double x : {0.0, 0.31})
    {
        typename Kernel::coordinate_type k;
        k(0)                = x;
        k(1)                = -0.47;
        k(2)                = 0.63;
        const auto dense    = reciprocal_operator_reference(kernel, k, sr, si);
        const auto factored = kernel.prepare_reciprocal_space(k).apply(sr, si);
        for (std::size_t c = 0; c < tr.size; ++c)
        {
            REQUIRE(factored.real.data()[c] ==
                    Catch::Approx(dense.real.data()[c]).epsilon(0).margin(2.e-12));
            REQUIRE(factored.imaginary.data()[c] ==
                    Catch::Approx(dense.imaginary.data()[c]).epsilon(0).margin(2.e-12));
        }
        if constexpr (StrainKernel<Kernel>)
        {
            const StrainDerivativeKernel derivative(kernel);
            const auto response = derivative.prepare_reciprocal_space(k).apply(sr, si);
            const auto strain   = kernel.prepare_reciprocal_strain(k).contract(sr, si, tr, ti);
            for (std::size_t ab = 0; ab < 9; ++ab)
            {
                double expected{};
                for (std::size_t c = 0; c < tr.size; ++c)
                    expected += tr.data()[c] * response.real.data()[9 * c + ab] +
                                ti.data()[c] * response.imaginary.data()[9 * c + ab];
                REQUIRE(strain.data()[ab] == Catch::Approx(expected).epsilon(0).margin(2.e-12));
            }
        }
    }
}
}  // namespace

TEST_CASE("Separable Fourier factors preserve complex multipole fields and strains",
          "[strain][particle_mesh]")
{
    check_separable_reciprocal(SymmetricMultipoleKernel<0, 1>(0.7));
    check_separable_reciprocal(SymmetricMultipoleKernel<1, 2>(0.7));
    check_separable_reciprocal(SymmetricMultipoleKernel<2, 3>(0.7));
    check_separable_reciprocal(SymmetricMultipoleKernel<3, 4>(0.7));
    check_separable_reciprocal(SymmetricMultipoleKernel<4, 5>(0.7));
    check_separable_reciprocal(TesseralMultipoleKernel<4, 4>(0.7));
    check_separable_reciprocal(TesseralMultipoleKernel<3, 3>(
        0.7, {.source_convention = MultipoleKernelConvention::raw_derivative}));
    check_separable_reciprocal(SpatialDerivativeBundle<SymmetricMultipoleKernel<4, 1>, 4>(
        SymmetricMultipoleKernel<4, 1>(0.7)));
    check_separable_reciprocal(SpatialDerivativeBundle<TesseralMultipoleKernel<2, 1>, 4>(
        TesseralMultipoleKernel<2, 1>(0.7)));
}

TEST_CASE("Tesseral reciprocal strain accepts a tesseral target axis", "[strain][multipole]")
{
    using Kernel    = TesseralReciprocalStrainKernel<2, 3>;
    using Cartesian = TesseralMultipoleKernel<2, 3>;
    using Target    = multipole::TesseralSource<3>;
    using Packed    = multipole::SymmetricSource<3>;
    static_assert(std::same_as<typename ReciprocalStrainTraits<Kernel>::source_type,
                               multipole::TesseralSource<2>>);
    static_assert(std::same_as<typename ReciprocalStrainTraits<Kernel>::target_type, Target>);
    static_assert(libewald::detail::PreparedReciprocalStrainKernel<Kernel>);

    typename Kernel::source_type sr{}, si{};
    Target                       tr{}, ti{};
    for (std::size_t c = 0; c < sr.size; ++c)
    {
        sr.data()[c] = 0.13 + 0.02 * c;
        si.data()[c] = -0.07 + 0.01 * c;
    }
    for (std::size_t c = 0; c < tr.size; ++c)
    {
        tr.data()[c] = -0.2 + 0.03 * c;
        ti.data()[c] = 0.11 - 0.01 * c;
    }

    for (const auto options : {MultipoleOptions{},
                               MultipoleOptions{MultipoleKernelConvention::raw_derivative},
                               MultipoleOptions{MultipoleKernelConvention::physical_potential,
                                                MultipoleResultConvention::electric_field}})
    {
        const Kernel    kernel(0.7, options);
        const Cartesian cartesian(0.7, options);
        for (double x : {0.0, 0.31})
        {
            Tensor<double, 3> k;
            k(0) = x;
            k(1) = -0.47;
            k(2) = 0.63;

            const auto actual = kernel.prepare_reciprocal_strain(k).contract(sr, si, tr, ti);
            const auto packed_operator = cartesian.prepare_reciprocal_strain(k);
            Packed packed_real = multipole::pack_symmetric<3>(multipole::expand_tesseral<3>(tr));
            Packed packed_imag = multipole::pack_symmetric<3>(multipole::expand_tesseral<3>(ti));
            for (std::size_t c = 0; c < Packed::size; ++c)
            {
                const auto multiplicity =
                    static_cast<double>(multipole::detail::symmetric_multiplicity<3>(c));
                packed_real.data()[c] *= multiplicity;
                packed_imag.data()[c] *= multiplicity;
            }
            const auto expected = packed_operator.contract(sr, si, packed_real, packed_imag);
            for (std::size_t ab = 0; ab < 9; ++ab)
                REQUIRE(actual.data()[ab] ==
                        Catch::Approx(expected.data()[ab]).epsilon(0).margin(2e-12));
        }
    }
}

TEST_CASE("Derived reciprocal kernels explicitly override their prepared Fourier map",
          "[particle_mesh]")
{
    struct ModifiedKernel : SymmetricMultipoleKernel<1, 1>
    {
        using Base = SymmetricMultipoleKernel<1, 1>;
        using Base::Base;
        auto prepare_reciprocal_space(const coordinate_type& k) const noexcept
        {
            auto op = Base::prepare_reciprocal_space(k);
            for (std::size_t c = 0; c < result_type::size; ++c)
            {
                op.field.real.data()[c] *= 0.7;
                op.field.imaginary.data()[c] *= 0.7;
            }
            return op;
        }
    };
    const ModifiedKernel            kernel(0.7);
    ModifiedKernel::coordinate_type k;
    k(0) = 0.3;
    k(1) = -0.4;
    k(2) = 0.5;
    ModifiedKernel::source_type source;
    source(0) = 0.8;
    source(1) = -0.3;
    source(2) = 0.2;
    const auto expected =
        ModifiedKernel::Base(0.7).prepare_reciprocal_space(k).apply(source, source);
    const auto actual = kernel.prepare_reciprocal_space(k).apply(source, source);
    for (std::size_t c = 0; c < actual.real.size; ++c)
    {
        REQUIRE(actual.real.data()[c] == Catch::Approx(0.7 * expected.real.data()[c]));
        REQUIRE(actual.imaginary.data()[c] == Catch::Approx(0.7 * expected.imaginary.data()[c]));
    }
}

TEST_CASE("Factored multipole strain matches all ordered rank pairs", "[strain][multipole]")
{
    using Interpolation = DynamicBSplineInterpolation<double>;
    using Reduction = PreparedMultipoleReciprocalStrain<OpenMPExecutor, Interpolation, 1, 2, 3, 4>;
    const OpenMPExecutor                 executor(2);
    const ParticleMeshParameters<double> parameters{{7, 8, 9}, {3, 2.2}};
    const Interpolation                  interpolation(5);
    const Reduction::weights_type        weights{.7, -.3, .2, -.09};
    for (const auto transform : {FftTransform::complex, FftTransform::real})
    {
        auto                               cell = cell_for_strain();
        std::array<std::vector<double>, 4> coefficients;
        const auto                         stored = spectral_grid(parameters.grid, transform);
        const auto                         make_spectrum = [&](std::size_t index)
        {
            const auto rank = index + 1, components = (rank + 1) * (rank + 2) / 2;
            auto&      data = coefficients[index];
            data.resize(2 * components * stored.point_count());
            ComplexView<double> values(data.data(), data.size() / 2);
            for (std::size_t c = 0; c < components; ++c)
                for (std::size_t i = 0; i < stored.point_count(); ++i)
                {
                    const auto f = libewald::mesh::grid_frequency(parameters.grid,
                                                                  i / (stored.y * stored.z),
                                                                  (i / stored.z) % stored.y,
                                                                  i % stored.z);
                    // Rank-dependent real-field phases exercise odd/even cross terms.
                    const double phase = rank * (.13 * f.x + .27 * f.y - .19 * f.z) + c * .03 * f.x;
                    values.real(c * stored.point_count() + i) = .02 * (c + 1) * std::cos(phase);
                    values.imaginary(c * stored.point_count() + i) =
                        -.02 * (c + 1) * std::sin(phase);
                }
            return MeshSpectrum<double>{
                {data.data(), data.size() / 2}, cell, parameters.grid, components, transform};
        };
        Reduction::spectra_type spectra{
            make_spectrum(0), make_spectrum(1), make_spectrum(2), make_spectrum(3)};
        const auto saved = coefficients;
        Reduction  reduction(cell, parameters, .7, interpolation, executor, transform);
        auto       work = reduction.make_workspace(executor);
        for (int update = 0; update < 2; ++update)
        {
            if (update)
            {
                auto lattice = cell.lattice();
                lattice(0, 1) += .2;
                lattice(2, 2) += .1;
                cell = PeriodicCell<double>(lattice);
                for (auto& s : spectra) s.cell = cell;
                reduction.update_cell(cell, executor);
                work = reduction.make_workspace(executor);
            }
            Tensor<double, 3, 3> expected{}, actual{};
            const auto           pair = [&]<std::size_t Source, std::size_t Target>()
            {
                using Kernel = SymmetricMultipoleKernel<Source, Target>;
                typename Kernel::result_type multiplicities;
                for (std::size_t c = 0; c < multiplicities.size; ++c)
                    multiplicities.data()[c] = multipole::detail::symmetric_multiplicity<Target>(c);
                PreparedReciprocalStrain reference(cell,
                                                   parameters,
                                                   Kernel(.7),
                                                   multiplicities,
                                                   interpolation,
                                                   executor,
                                                   transform);
                auto                     scratch = reference.make_workspace(executor);
                Tensor<double, 3, 3>     result{};
                reference.evaluate_into(
                    spectra[Source - 1], spectra[Target - 1], &result, scratch, executor);
                for (std::size_t ab = 0; ab < 9; ++ab)
                    expected.data()[ab] +=
                        weights[Source - 1] * weights[Target - 1] * result.data()[ab];
            };
            const auto row = [&]<std::size_t Source>()
            {
                pair.template operator()<Source, 1>();
                pair.template operator()<Source, 2>();
                pair.template operator()<Source, 3>();
                pair.template operator()<Source, 4>();
            };
            row.template operator()<1>();
            row.template operator()<2>();
            row.template operator()<3>();
            row.template operator()<4>();
            reduction.evaluate_into(spectra, weights, &actual, work, executor);
            for (std::size_t ab = 0; ab < 9; ++ab)
                REQUIRE(actual.data()[ab] == Catch::Approx(expected.data()[ab]).margin(1e-12));
            reduction.evaluate_into(spectra, {}, &actual, work, executor);
            for (std::size_t ab = 0; ab < 9; ++ab) REQUIRE(actual.data()[ab] == 0);
        }
        REQUIRE(coefficients == saved);
    }
}
