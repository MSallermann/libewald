#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/evaluation.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/yukawa.hpp>
#include <libewald/strain.hpp>

#include "../../examples/coupled_yukawa.hpp"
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
    detail::field_for_tensor_t<typename Kernel::source_type> sources(3);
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
    SECTION("Yukawa potential") { check_strain(YukawaChargeKernel<>(0.7, 0.6), evaluate); }
    SECTION("Charge field") { check_strain(CartesianMultipoleKernel<0, 0>(0.7), evaluate); }
    SECTION("Charge field gradient")
    {
        check_strain(CartesianMultipoleKernel<0, 1>(0.7), evaluate);
    }
    SECTION("Dipole field") { check_strain(CartesianMultipoleKernel<1, 0>(0.7), evaluate); }
    SECTION("Dipole field gradient")
    {
        check_strain(CartesianMultipoleKernel<1, 1>(0.7), evaluate);
    }
    SECTION("Quadrupole field gradient")
    {
        check_strain(CartesianMultipoleKernel<2, 1, MultipoleKernelConvention::raw_derivative>(0.7),
                     evaluate);
    }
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
    const ParticleMeshParameters<> parameters{{9, 9, 9}, 2.3, 7.2};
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
