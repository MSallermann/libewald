#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/multipole_conversion.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>

#include "../common/kernel_value.hpp"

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

TEST_CASE("rank-3 packed symmetric multipoles contract without Cartesian expansion", "[multipole]")
{
    using Cartesian = libewald::CartesianMultipoleKernel<3, 1>;
    using Packed    = libewald::SymmetricMultipoleKernel<3, 1>;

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
    const auto      expected =
        libewald::contract(kernel_test::real_space(cartesian, displacement), expanded);
    const auto actual =
        kernel_test::contract(packed, kernel_test::real_space(packed, displacement), source);
    require_close(actual, expected);
}

TEST_CASE("rank-4 tesseral multipoles support arbitrary compile-time rank", "[multipole]")
{
    using Cartesian = libewald::CartesianMultipoleKernel<4, 1>;
    using Tesseral  = libewald::TesseralMultipoleKernel<4, 1>;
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
    const auto      expected =
        libewald::contract(kernel_test::real_space(cartesian, displacement), expanded);
    const auto actual =
        kernel_test::contract(tesseral, kernel_test::real_space(tesseral, displacement), source);
    require_close(actual, expected);
}

static_assert(libewald::multipole::symmetric_component_count<4> == 15);
static_assert(libewald::multipole::TesseralSource<4>::size == 9);
static_assert(libewald::EwaldKernel<libewald::TesseralMultipoleKernel<4, 1>>);
