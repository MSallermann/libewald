#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/multipole_conversion.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <numbers>
#include <type_traits>

#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>

#include "evaluate_reference.hpp"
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

    typename Cartesian::zero_mode_context_type cartesian_context;
    typename Symmetric::zero_mode_context_type symmetric_context;
    typename Tesseral::zero_mode_context_type  tesseral_context;
    const auto cartesian = test_support::mesh(cell,
                                              Cartesian(0.7),
                                              positions,
                                              cartesian_sources,
                                              cutoffs,
                                              grid,
                                              cartesian_context,
                                              libewald::FftwBackend<>{1});
    const auto symmetric = test_support::mesh(cell,
                                              Symmetric(0.7),
                                              positions,
                                              symmetric_sources,
                                              cutoffs,
                                              grid,
                                              symmetric_context,
                                              libewald::FftwBackend<>{1});
    const auto tesseral  = test_support::mesh(cell,
                                              Tesseral(0.7),
                                              positions,
                                              tesseral_sources,
                                              cutoffs,
                                              grid,
                                              tesseral_context,
                                              libewald::FftwBackend<>{1});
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
