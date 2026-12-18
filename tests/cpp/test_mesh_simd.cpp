#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/ewald/mesh/simd/interpolation.hpp>
#include <libewald/execution/host.hpp>
#include <vector>

TEST_CASE("SIMD gathers read native real and complex spatial rows", "[mesh][simd][real_fft]")
{
    using namespace libewald;
    const auto check = []<class Real>()
    {
        const SerialExecutor e;
        Tensor<Real, 3, 3>   lattice{};
        for (std::size_t a = 0; a < 3; ++a) lattice(a, a) = Real{6};
        const PeriodicCell<Real> cell(lattice);
        TensorField<Real, 3>     positions(35);
        for (std::size_t i = 0; i < positions.size(); ++i)
            for (std::size_t a = 0; a < 3; ++a)
                positions(i, a) = Real(std::sin(double(i * 3 + a)) * 7);
        TensorField<Real, 10> expected(35), actual(35);
        for (const GridShape grid : {GridShape{7, 6, 8}, GridShape{8, 7, 9}})
            for (const auto kind : {FftTransform::complex, FftTransform::real})
            {
                std::vector<Real> storage(20 * spectral_grid(grid, kind).point_count());
                SpatialView<Real> mesh(storage.data(), grid, 10, kind);
                for (std::size_t i = 0; i < mesh.size(); ++i)
                    mesh.real(i) = Real(std::sin(.17 * double(i)));
                detail::submit_mesh_gather(
                    BSplineMeshInterpolation<5, Real>{}, cell, grid, positions, mesh, expected, e);
                const auto verify = [&](const auto& interpolation)
                {
                    detail::submit_mesh_gather(
                        interpolation, cell, grid, positions, mesh, actual, e);
                    for (std::size_t i = 0; i < 350; ++i)
                        REQUIRE(actual.data()[i] ==
                                Catch::Approx(expected.data()[i])
                                    .margin(std::same_as<Real, float> ? 2e-6 : 2e-14));
                };
                verify(SimdBSplineMeshInterpolation<5, Real, MeshSimdAxis::stencil>{});
                verify(SimdBSplineMeshInterpolation<5, Real, MeshSimdAxis::particles>{});
            }
    };
    check.template operator()<float>();
    check.template operator()<double>();
}
