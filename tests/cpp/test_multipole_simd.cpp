#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/ewald/summation/real_space.hpp>
#include <libewald/kernels/simd/multipole.hpp>
#include <span>
#include <vector>

namespace
{
template <class Kernel, std::size_t MaxOrder>
void check_radial_difference()
{
    using Real = typename Kernel::scalar_type;
    const Kernel kernel(Real{0.25}), correction(Real{0.7});
    const auto   width = Kernel::vector_width();
    for (const std::size_t count :
         {std::size_t{0}, std::size_t{1}, width, width + 1, 2 * width + 3})
    {
        // Component-major tiles exercise both vector blocks and scalar tails.
        libewald::summation::RealSpaceTileField<typename Kernel::coordinate_type> coordinates(
            count);
        libewald::summation::RealSpaceTileField<typename Kernel::source_type> moments(count);
        auto r = coordinates.view(count);
        auto s = moments.view(count);
        for (std::size_t i = 0; i < count; ++i)
        {
            for (std::size_t a = 0; a < 3; ++a) r(i, a) = Real(0.9 + .2 * a + .1 * i);
            auto       source = s[i];
            const auto offsets =
                libewald::detail::logical_offsets<0, Kernel::source_type::rank>(source);
            for (std::size_t c = 0; c < Kernel::source_type::size; ++c)
                source.data()[offsets[c]] = Real(std::sin(double(i + c + 1)));
        }
        std::array<std::vector<Real>, MaxOrder + 1> values;
        [&]<std::size_t... Order>(std::index_sequence<Order...>)
        {
            (values[Order].resize(
                 Kernel::template spatial_derivative_kernel<Order>::result_type::size * count),
             ...);
        }(std::make_index_sequence<MaxOrder + 1>{});
        const auto output = [&]<std::size_t Order>(std::size_t component)
        { return std::span<Real>(values[Order]).subspan(component * count, count); };
        kernel.template evaluate_real_space_difference_derivatives_tile<MaxOrder>(
            r, s, output, Real{0.7});
        const auto verify = [&]<std::size_t Order>(bool difference)
        {
            for (std::size_t i = 0; i < count; ++i)
            {
                typename Kernel::coordinate_type displacement;
                for (std::size_t a = 0; a < 3; ++a) displacement(a) = r(i, a);
                const auto a = kernel.template spatial_derivative<Order>().evaluate_real_space(
                    displacement, s[i]);
                const auto b = correction.template spatial_derivative<Order>().evaluate_real_space(
                    displacement, s[i]);
                Real norm{1};
                for (std::size_t c = 0; c < a.size; ++c)
                    norm =
                        std::max(norm, std::abs(a.data()[c] - (difference ? b.data()[c] : Real{})));
                for (std::size_t c = 0; c < a.size; ++c)
                    REQUIRE(std::abs(values[Order][c * count + i] -
                                     (a.data()[c] - (difference ? b.data()[c] : Real{}))) <=
                            (std::same_as<Real, float> ? Real(5e-4) : Real(2e-10)) * norm);
            }
        };
        [&]<std::size_t... Order>(std::index_sequence<Order...>)
        {
            (verify.template operator()<Order>(true), ...);
        }(std::make_index_sequence<MaxOrder + 1>{});
        kernel.template evaluate_real_space_derivatives_tile<MaxOrder>(r, s, output);
        [&]<std::size_t... Order>(std::index_sequence<Order...>)
        {
            (verify.template operator()<Order>(false), ...);
        }(std::make_index_sequence<MaxOrder + 1>{});
    }
}
}  // namespace

TEST_CASE("SIMD radial differences contract once across derivative orders", "[simd][multipole]")
{
    check_radial_difference<libewald::SimdSymmetricMultipoleKernel<4, 1, double>, 4>();
    check_radial_difference<libewald::SimdSymmetricMultipoleKernel<2, 1, float>, 2>();
    check_radial_difference<libewald::SimdCartesianMultipoleKernel<2, 1, double>, 1>();
    check_radial_difference<libewald::SimdTesseralMultipoleKernel<2, 1, double>, 1>();
}
