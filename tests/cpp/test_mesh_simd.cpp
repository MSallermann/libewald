#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <libewald/ewald/mesh/simd/interpolation.hpp>
#include <libewald/execution/host.hpp>
#include <limits>
#include <vector>

TEST_CASE("SIMD differentiated assignment owns slabs and preserves source maps",
          "[mesh][simd][mesh_weights][scatter]")
{
    using namespace libewald;
    const auto check = []<class Real, std::size_t Order, std::size_t Derivatives>()
    {
        using Map = DifferentialMap<Real, 6, 2, Derivatives, 128>;
        Map map;
        for (std::size_t dx = 0; dx <= Derivatives; ++dx)
            for (std::size_t dy = 0; dx + dy <= Derivatives; ++dy)
                for (std::size_t dz = 0; dx + dy + dz <= Derivatives; ++dz)
                {
                    const auto t = map.term_count;
                    map.add(t % 6, t % 2, {dx, dy, dz}, Real(.3 / double(t + 1)));
                }
        map.add(0, 0, {}, Real(-.17));
        map.add(1, 0, {}, Real(.23));
        Tensor<Real, 3, 3> lattice{};
        for (std::size_t a = 0; a < 3; ++a) lattice(a, a) = Real{6};
        lattice(0, 1) = Real(.4);
        lattice(2, 0) = Real(-.3);
        const PeriodicCell<Real>    cell(lattice);
        std::vector<Real>           position_storage(35 * 8, Real{123});
        TensorFieldView<Real, 3>    positions(position_storage.data() + 34 * 8, 35, {-8, 2});
        std::vector<Real>           source_storage(35 * 20, Real{-123});
        TensorFieldView<Real, 2, 3> sources(source_storage.data() + 34 * 20, 35, {-20, 8, 2});
        for (std::size_t p = 0; p < positions.size(); ++p)
        {
            for (std::size_t a = 0; a < 3; ++a)
                positions(p, a) = p % 2 ? Real{0} : Real(13 * std::sin(.43 * p + a));
            for (std::size_t c = 0; c < 6; ++c)
                sources(p, c / 3, c % 3) = Real(.2 * std::cos(.7 * p + c));
        }
        for (const GridShape grid : {GridShape{2, 3, 2}, GridShape{7, 6, 9}})
            for (auto transform : {FftTransform::complex, FftTransform::real})
            {
                CAPTURE(Order, Derivatives, grid.x, grid.z, transform);
                // Nonzero padding/imaginary sentinels must survive row updates.
                std::vector<Real> initial(4 * spectral_grid(grid, transform).point_count(),
                                          Real{-7});
                SpatialView<Real> initial_mesh(initial.data(), grid, 2, transform);
                for (std::size_t i = 0; i < initial_mesh.size(); ++i)
                    initial_mesh.real(i) = Real(.25);
                auto              reference = initial;
                SpatialView<Real> expected(reference.data(), grid, 2, transform);
                // Independent direct term/point sum, including source-side parity.
                for (int repeat = 0; repeat < 2; ++repeat)
                    for (std::size_t p = 0; p < positions.size(); ++p)
                    {
                        const auto stencil = derivative_stencil<Derivatives>(
                            BSplineMeshInterpolation<Order, Real>{}, cell, grid, positions[p]);
                        map.for_each_weight(
                            DifferentialSide::source,
                            stencil,
                            grid,
                            [&](std::size_t point,
                                std::size_t input,
                                std::size_t output,
                                Real        weight)
                            {
                                expected.real(output * grid.point_count() + point) +=
                                    sources(p, input / 3, input % 3) * weight;
                            });
                    }
                const auto verify = [&](const auto& interpolation)
                {
                    std::vector<Real> serial;
                    for (std::size_t workers : {1u, 2u, 4u})
                    {
                        const OpenMPExecutor executor(workers);
                        auto                 actual = initial;
                        SpatialView<Real>    mesh(actual.data(), grid, 2, transform);
                        const auto           slabs = std::min(workers, grid.x);
                        for (int repeat = 0; repeat < 2; ++repeat)
                            executor.for_each(
                                slabs,
                                [&](std::size_t slab)
                                {
                                    interpolation.template scatter_differential_slab<Map>(
                                        cell,
                                        grid,
                                        map.terms.data(),
                                        map.term_count,
                                        positions,
                                        sources,
                                        mesh,
                                        grid.x * slab / slabs,
                                        grid.x * (slab + 1) / slabs);
                                });
                        for (std::size_t i = 0; i < actual.size(); ++i)
                            REQUIRE(actual[i] ==
                                    Catch::Approx(reference[i])
                                        .epsilon(0)
                                        .margin(std::same_as<Real, float> ? 8e-5 : 8e-13));
                        if (workers == 1)
                            serial = actual;
                        else
                            REQUIRE(actual == serial);
                        const auto saved = actual;
                        interpolation.template scatter_differential_slab<Map>(
                            cell, grid, map.terms.data(), 0, positions, sources, mesh, 0, grid.x);
                        interpolation.template scatter_differential_slab<Map>(cell,
                                                                              grid,
                                                                              map.terms.data(),
                                                                              map.term_count,
                                                                              positions,
                                                                              sources,
                                                                              mesh,
                                                                              0,
                                                                              0);
                        const TensorField<Real, 3>    empty_positions(0);
                        const TensorField<Real, 2, 3> empty_sources(0);
                        interpolation.template scatter_differential_slab<Map>(cell,
                                                                              grid,
                                                                              map.terms.data(),
                                                                              map.term_count,
                                                                              empty_positions,
                                                                              empty_sources,
                                                                              mesh,
                                                                              0,
                                                                              grid.x);
                        REQUIRE(actual == saved);
                    }
                };
                verify(SimdBSplineMeshInterpolation<Order, Real>{});
                verify(SimdBSplineMeshInterpolation<Order, Real, MeshSimdAxis::particles>{});
                verify(SimdDynamicBSplineInterpolation<Real>{Order});
            }
    };
    const auto precisions = [&]<class Real>()
    {
        check.template operator()<Real, 2, 0>();
        check.template operator()<Real, 4, 0>();
        check.template operator()<Real, 5, 3>();
        check.template operator()<Real, 8, 6>();
    };
    precisions.template operator()<float>();
    precisions.template operator()<double>();
}

TEST_CASE("SIMD differentiated gathers preserve sparse maps, tails and strided outputs",
          "[mesh][simd][mesh_weights]")
{
    using namespace libewald;
    const auto check = []<class Real, std::size_t Order, std::size_t Derivatives>()
    {
        using Map = DifferentialMap<Real, 2, 6, Derivatives, 128>;
        Map map;
        for (std::size_t dx = 0; dx <= Derivatives; ++dx)
            for (std::size_t dy = 0; dx + dy <= Derivatives; ++dy)
                for (std::size_t dz = 0; dx + dy + dz <= Derivatives; ++dz)
                {
                    const auto t = map.term_count;
                    map.add(t % 2, t % 5, {dx, dy, dz}, Real(.3 / double(t + 1)));
                }
        map.add(0, 0, {}, Real(-.17));  // Duplicate and mixed input-channel contributions.
        map.add(1, 0, {}, Real(.23));
        Tensor<Real, 3, 3> lattice{};
        for (std::size_t a = 0; a < 3; ++a) lattice(a, a) = Real{6};
        lattice(0, 1) = Real(.4);
        lattice(2, 0) = Real(-.3);
        const PeriodicCell<Real> cell(lattice);
        std::vector<Real>        position_storage(35 * 8, Real{123});
        TensorFieldView<Real, 3> positions(position_storage.data() + 34 * 8, 35, {-8, 2});
        for (std::size_t p = 0; p < positions.size(); ++p)
            for (std::size_t a = 0; a < 3; ++a)
                positions(p, a) = p == 0 ? Real{0} : Real(13 * std::sin(.43 * p + a));
        for (const GridShape grid : {GridShape{2, 3, 2}, GridShape{7, 6, 9}})
            for (const auto transform : {FftTransform::complex, FftTransform::real})
            {
                CAPTURE(Order, Derivatives, grid.x, grid.z, transform);
                std::vector<Real> storage(4 * spectral_grid(grid, transform).point_count(),
                                          std::numeric_limits<Real>::quiet_NaN());
                SpatialView<Real> mesh(storage.data(), grid, 2, transform);
                for (std::size_t i = 0; i < mesh.size(); ++i)
                    mesh.real(i) = Real(std::sin(.17 * double(i)));
                TensorField<Real, 6> reference(35);
                for (std::size_t p = 0; p < positions.size(); ++p)
                {
                    const auto stencil = derivative_stencil<Derivatives>(
                        BSplineMeshInterpolation<Order, Real>{}, cell, grid, positions[p]);
                    // Direct point/term sum is independent of the SIMD contractions.
                    map.for_each_weight(
                        DifferentialSide::target,
                        stencil,
                        grid,
                        [&](std::size_t point, std::size_t input, std::size_t output, Real weight)
                        {
                            reference(p, output) +=
                                weight * mesh.real(input * grid.point_count() + point);
                        });
                }
                const auto verify = [&](const auto& interpolation)
                {
                    std::vector<Real>           actual(35 * 20, Real{-7}), expected = actual;
                    TensorFieldView<Real, 2, 3> output(actual.data() + 34 * 20, 35, {-20, 8, 2});
                    TensorFieldView<Real, 2, 3> wanted(expected.data() + 34 * 20, 35, {-20, 8, 2});
                    interpolation.template gather_differential_batch<Map>(cell,
                                                                          grid,
                                                                          map.terms.data(),
                                                                          map.term_count,
                                                                          positions,
                                                                          mesh,
                                                                          output,
                                                                          0,
                                                                          33);
                    interpolation.template gather_differential_batch<Map, true>(cell,
                                                                                grid,
                                                                                map.terms.data(),
                                                                                map.term_count,
                                                                                positions,
                                                                                mesh,
                                                                                output,
                                                                                2,
                                                                                31);
                    interpolation.template gather_differential_batch<Map>(cell,
                                                                          grid,
                                                                          map.terms.data(),
                                                                          map.term_count,
                                                                          positions,
                                                                          mesh,
                                                                          output,
                                                                          35,
                                                                          0);
                    for (std::size_t p = 0; p < 33; ++p)
                        for (std::size_t c = 0; c < 6; ++c)
                            wanted(p, c / 3, c % 3) = reference(p, c) * (p < 2 ? Real{1} : Real{2});
                    const auto compare = [&]
                    {
                        for (std::size_t i = 0; i < actual.size(); ++i)
                            REQUIRE(actual[i] ==
                                    Catch::Approx(expected[i])
                                        .epsilon(0)
                                        .margin(std::same_as<Real, float> ? 2e-5 : 2e-13));
                    };
                    compare();
                    // An empty map overwrites with zero, and adds nothing in Add mode.
                    interpolation.template gather_differential_batch<Map>(
                        cell, grid, map.terms.data(), 0, positions, mesh, output, 1, 1);
                    interpolation.template gather_differential_batch<Map, true>(
                        cell, grid, map.terms.data(), 0, positions, mesh, output, 2, 1);
                    for (std::size_t c = 0; c < 6; ++c) wanted(1, c / 3, c % 3) = Real{0};
                    compare();
                };
                verify(SimdBSplineMeshInterpolation<Order, Real>{});
                verify(SimdBSplineMeshInterpolation<Order, Real, MeshSimdAxis::particles>{});
                verify(SimdDynamicBSplineInterpolation<Real>{Order});
            }
    };
    const auto precisions = [&]<class Real>()
    {
        check.template operator()<Real, 2, 0>();
        check.template operator()<Real, 3, 1>();
        check.template operator()<Real, 4, 1>();
        check.template operator()<Real, 5, 3>();
        check.template operator()<Real, 8, 6>();
    };
    precisions.template operator()<float>();
    precisions.template operator()<double>();
}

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
                libewald::mesh::submit_mesh_gather(
                    BSplineMeshInterpolation<5, Real>{}, cell, grid, positions, mesh, expected, e);
                const auto verify = [&](const auto& interpolation)
                {
                    libewald::mesh::submit_mesh_gather(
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

#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/simd/multipole.hpp>

namespace
{
template <class Kernel>
concept SimdMeshDecomposition = requires(const Kernel& kernel) {
    requires std::same_as<Kernel, typename Kernel::mesh_decomposition_kernel>;
    kernel.mesh_decomposition();
};
static_assert(SimdMeshDecomposition<libewald::SimdCartesianMultipoleKernel<1, 0>>);
static_assert(SimdMeshDecomposition<libewald::SimdSymmetricMultipoleKernel<1, 0>>);
static_assert(SimdMeshDecomposition<libewald::SimdTesseralMultipoleKernel<1, 0>>);
static_assert(SimdMeshDecomposition<
              libewald::SpatialDerivativeBundle<libewald::SimdSymmetricMultipoleKernel<0, 0>, 1>>);
}  // namespace

TEST_CASE("SIMD charge bundles support spectral and mesh derivatives", "[mesh][simd][mesh_weights]")
{
    using namespace libewald;
    using Scalar = SpatialDerivativeBundle<SymmetricMultipoleKernel<0, 0>, 1>;
    using Simd   = SpatialDerivativeBundle<SimdSymmetricMultipoleKernel<0, 0>, 1>;
    const Scalar         scalar(SymmetricMultipoleKernel<0, 0>(.7));
    const Simd           simd(SimdSymmetricMultipoleKernel<0, 0>(.7));
    const OpenMPExecutor executor(2);
    Tensor<double, 3, 3> lattice{};
    for (std::size_t a = 0; a < 3; ++a) lattice(a, a) = 6;
    lattice(0, 1) = .3;
    const PeriodicCell                                        cell(lattice);
    TensorField<double, 3>                                    positions(35);
    libewald::detail::field_for_tensor_t<Scalar::source_type> sources(35);
    libewald::detail::field_for_tensor_t<Scalar::result_type> expected(35), actual(35);
    for (std::size_t p = 0; p < positions.size(); ++p)
    {
        for (std::size_t a = 0; a < 3; ++a) positions(p, a) = 3 + 2.5 * std::sin(.43 * p + a);
        sources[p].data()[0] = .25 * std::cos(.7 * p);
    }
    Scalar::zero_mode_context_type context;
    context.volume = cell.volume();
    const AllPairsNeighborList rows(positions.size());
    for (auto method : {MeshDifferentiation::spectral, MeshDifferentiation::mesh_weights})
        for (auto transform : {FftTransform::complex, FftTransform::real})
        {
            const ParticleMeshParameters<double> parameters{{8, 9, 10}, {2, 2.8}, method};
            PreparedPlan                         scalar_plan(
                cell,
                parameters,
                std::vector<FieldKernel<double, OpenMPExecutor, BSplineMeshInterpolation<5>>>{
                    scalar},
                FftwBackend<>(1, transform),
                BSplineMeshInterpolation<5>{},
                executor);
            const auto verify = [&]<class Interpolation>(Interpolation interpolation)
            {
                PreparedPlan simd_plan(
                    cell,
                    parameters,
                    std::vector<FieldKernel<double, OpenMPExecutor, Interpolation>>{simd},
                    FftwBackend<>(1, transform),
                    interpolation,
                    executor);
                auto scalar_work = scalar_plan.make_workspace(executor);
                auto simd_work   = simd_plan.make_workspace(executor);
                for (auto stage : {EwaldStage::reciprocal_space, EwaldStage::complete})
                {
                    scalar_plan.evaluate_into(
                        positions.view(),
                        sources.view(),
                        std::array{FieldOutput<double>{expected.view(), context}},
                        scalar_work,
                        rows,
                        executor,
                        stage);
                    simd_plan.evaluate_into(positions.view(),
                                            sources.view(),
                                            std::array{FieldOutput<double>{actual.view(), context}},
                                            simd_work,
                                            rows,
                                            executor,
                                            stage);
                    for (std::size_t p = 0; p < positions.size(); ++p)
                        for (std::size_t c = 0; c < Scalar::result_type::size; ++c)
                            REQUIRE(actual[p].data()[c] ==
                                    Catch::Approx(expected[p].data()[c]).margin(2e-12));
                }
            };
            verify(SimdBSplineMeshInterpolation<5>{});
            verify(SimdDynamicBSplineInterpolation<>{5});
            if (method == MeshDifferentiation::mesh_weights)
            {
                REQUIRE_THROWS_AS(verify(SimdBSplineMeshInterpolation<2>{}), std::invalid_argument);
                REQUIRE_THROWS_AS(verify(SimdDynamicBSplineInterpolation<>{2}),
                                  std::invalid_argument);
            }
        }
}
#endif
