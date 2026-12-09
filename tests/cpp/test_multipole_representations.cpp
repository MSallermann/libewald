#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/multipole_conversion.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <libewald/tensor_contraction.hpp>
#include <numbers>
#include <type_traits>

#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
#include <libewald/particle_mesh.hpp>
#endif

namespace
{
template <class Left, class Right>
void require_close(const Left& left, const Right& right, double tolerance = 1.0e-12)
{
    REQUIRE(left.size == right.size);
    for (std::size_t component = 0; component < left.size; ++component)
        REQUIRE(left.data()[component] == Catch::Approx(right.data()[component]).margin(tolerance));
}
}  // namespace

TEST_CASE("packed symmetric multipoles contract without Cartesian expansion", "[multipole]")
{
    using Cartesian = libewald::CartesianMultipoleKernel<3>;
    using Packed    = libewald::SymmetricMultipoleKernel<3>;

    libewald::Tensor<double, 3> displacement;
    displacement(0) = 0.7;
    displacement(1) = -0.4;
    displacement(2) = 0.9;

    libewald::Tensor<double, 3, 3, 3> full_source;
    for (std::size_t component = 0; component < full_source.size; ++component)
        full_source.data()[component] = static_cast<double>(component + 1);
    const auto source   = libewald::multipole::pack_symmetric<3>(full_source);
    const auto expanded = libewald::multipole::expand_symmetric<3>(source);

    const Cartesian cartesian(0.8);
    const Packed    packed(0.8);
    const auto      expected = libewald::contract(cartesian.real_space(displacement), expanded);
    const auto      actual   = packed.contract(packed.real_space(displacement), source);
    require_close(actual, expected);
}

TEST_CASE("tesseral multipoles support arbitrary compile-time rank", "[multipole]")
{
    using Cartesian = libewald::CartesianMultipoleKernel<4>;
    using Tesseral  = libewald::TesseralMultipoleKernel<4>;
    using Source    = libewald::multipole::TesseralSource<4>;

    Source source;
    for (std::size_t component = 0; component < source.size; ++component)
        source.data()[component] = static_cast<double>(component + 1);
    const auto expanded = libewald::multipole::expand_tesseral<4>(source);
    const auto repacked = libewald::multipole::pack_tesseral<4>(expanded);
    require_close(repacked, source);

    libewald::Tensor<double, 3> displacement;
    displacement(0) = 0.7;
    displacement(1) = -0.4;
    displacement(2) = 0.9;
    const Cartesian cartesian(0.8);
    const Tesseral  tesseral(0.8);
    const auto      expected = libewald::contract(cartesian.real_space(displacement), expanded);
    const auto      actual   = tesseral.contract(tesseral.real_space(displacement), source);
    require_close(actual, expected);
}

static_assert(libewald::multipole::symmetric_component_count<4> == 15);
static_assert(libewald::multipole::TesseralSource<4>::size == 9);
static_assert(libewald::EwaldKernel<libewald::TesseralMultipoleKernel<4>>);

#ifdef LIBEWALD_HAS_FFTW
TEST_CASE("Compressed multipole representations agree through PME", "[multipole][pme]")
{
    using Cartesian = libewald::CartesianMultipoleKernel<2>;
    using Symmetric = libewald::SymmetricMultipoleKernel<2>;
    using Tesseral  = libewald::TesseralMultipoleKernel<2>;

    libewald::TensorField<double, 3> positions(2);
    positions(1, 0) = 2.0 * std::numbers::pi / 5.0;
    libewald::detail::field_for_tensor_t<typename Tesseral::source_type> tesseral_sources(2);
    tesseral_sources(0, 0) = 0.3;
    tesseral_sources(0, 1) = -0.5;
    tesseral_sources(0, 2) = 0.2;
    tesseral_sources(0, 3) = 0.7;
    tesseral_sources(0, 4) = -0.1;
    tesseral_sources(1, 0) = -0.4;
    tesseral_sources(1, 1) = 0.6;
    tesseral_sources(1, 2) = 0.1;
    tesseral_sources(1, 3) = -0.2;
    tesseral_sources(1, 4) = 0.8;

    libewald::detail::field_for_tensor_t<typename Cartesian::source_type> cartesian_sources(2);
    libewald::detail::field_for_tensor_t<typename Symmetric::source_type> symmetric_sources(2);
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
    {
        const auto full   = libewald::multipole::expand_tesseral<2>(tesseral_sources[particle]);
        const auto packed = libewald::multipole::pack_symmetric<2>(full);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) cartesian_sources(particle, i, j) = full(i, j);
        for (std::size_t component = 0; component < packed.size; ++component)
            symmetric_sources(particle, component) = packed.data()[component];
    }

    libewald::Tensor<double, 3, 3> lattice;
    for (std::size_t axis = 0; axis < 3; ++axis) lattice(axis, axis) = 2.0 * std::numbers::pi;
    const libewald::PeriodicCell<double>     cell(lattice);
    constexpr libewald::EwaldCutoffs<double> cutoffs{.real_space = 2.0, .reciprocal_space = 2.01};
    constexpr libewald::GridShape            grid{.x = 8, .y = 8, .z = 8};
    const libewald::AllPairsNeighborList     neighbors(positions.size());

    const auto evaluate = [&](const auto& kernel, const auto& sources)
    {
        const libewald::OpenMPExecutor   executor(1);
        const libewald::ParticleMeshPlan plan(
            cell,
            kernel,
            libewald::ParticleMeshParameters<double>{
                .grid                    = grid,
                .reciprocal_space_cutoff = cutoffs.reciprocal_space,
                .real_space_cutoff       = cutoffs.real_space},
            libewald::FftwBackend<>{1},
            libewald::CubicBSplineMeshInterpolation<>{},
            executor);
        libewald::ParticleMeshWorkspace workspace(plan, executor);
        libewald::detail::field_for_tensor_t<
            typename std::remove_cvref_t<decltype(kernel)>::result_type>
            result(positions.size());
        typename std::remove_cvref_t<decltype(kernel)>::zero_mode_context_type context;
        libewald::evaluate_into(
            plan, positions, sources, result.view(), context, workspace, neighbors, executor);
        return result;
    };

    const auto cartesian = evaluate(Cartesian(0.7), cartesian_sources);
    const auto symmetric = evaluate(Symmetric(0.7), symmetric_sources);
    const auto tesseral  = evaluate(Tesseral(0.7), tesseral_sources);
    for (std::size_t particle = 0; particle < positions.size(); ++particle)
        for (std::size_t component = 0; component < 3; ++component)
        {
            REQUIRE(symmetric(particle, component) ==
                    Catch::Approx(cartesian(particle, component)).margin(1.0e-10));
            REQUIRE(tesseral(particle, component) ==
                    Catch::Approx(cartesian(particle, component)).margin(1.0e-10));
        }
}
#endif
