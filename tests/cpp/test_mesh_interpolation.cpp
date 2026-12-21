#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <libewald/ewald/mesh/dynamic_interpolation.hpp>
#include <libewald/ewald/mesh/fft.hpp>
#include <libewald/ewald/mesh/interpolation.hpp>
#include <libewald/execution/host.hpp>
#include <numbers>
#include <vector>

namespace
{
class TestMeshBuffer
{
   public:
    using value_type = double;
    explicit TestMeshBuffer(std::size_t size) : values_(size) {}

    [[nodiscard]] std::size_t   size() const noexcept { return values_.size(); }
    void                        clear() noexcept { std::ranges::fill(values_, 0.0); }
    [[nodiscard]] double&       real(std::size_t index) noexcept { return values_[index]; }
    [[nodiscard]] const double& real(std::size_t index) const noexcept { return values_[index]; }

   private:
    std::vector<double> values_;
};

libewald::PeriodicCell<> unit_cell()
{
    libewald::PeriodicCell<>::matrix_type lattice;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        lattice(axis, axis) = 1.0;
    }
    return libewald::PeriodicCell<>(lattice);
}

}  // namespace

static_assert(libewald::MeshBuffer<TestMeshBuffer>);

TEST_CASE("Trilinear interpolation scatters over eight mesh points", "[mesh_interpolation]")
{
    const auto                       cell = unit_cell();
    constexpr libewald::GridShape    shape{.x = 4, .y = 4, .z = 4};
    libewald::TensorField<double, 3> positions(1);
    positions(0, 0) = 0.125;
    positions(0, 1) = 0.125;
    positions(0, 2) = 0.125;
    libewald::TensorField<double> sources(1);
    sources(0) = 8.0;
    TestMeshBuffer mesh(shape.point_count());

    libewald::scatter_to_mesh(
        libewald::TrilinearMeshInterpolation<>{}, cell, shape, positions, sources, mesh);

    for (std::size_t x = 0; x < shape.x; ++x)
    {
        for (std::size_t y = 0; y < shape.y; ++y)
        {
            for (std::size_t z = 0; z < shape.z; ++z)
            {
                const std::size_t point    = (x * shape.y + y) * shape.z + z;
                const double      expected = x < 2 && y < 2 && z < 2 ? 1.0 : 0.0;
                REQUIRE(mesh.real(point) == Catch::Approx(expected));
            }
        }
    }
}

TEST_CASE("Trilinear interpolation gathers with the assignment weights", "[mesh_interpolation]")
{
    const auto                       cell = unit_cell();
    constexpr libewald::GridShape    shape{.x = 4, .y = 4, .z = 4};
    libewald::TensorField<double, 3> positions(1);
    positions(0, 0) = 0.125;
    positions(0, 1) = 0.125;
    positions(0, 2) = 0.125;
    TestMeshBuffer mesh(shape.point_count());
    for (std::size_t point = 0; point < mesh.size(); ++point)
    {
        mesh.real(point) = static_cast<double>(point);
    }
    libewald::TensorField<double> results(1);

    libewald::gather_from_mesh(libewald::TrilinearMeshInterpolation<>{},
                               cell,
                               shape,
                               positions,
                               mesh,
                               results,
                               libewald::SerialExecutor{});

    REQUIRE(results(0) == Catch::Approx(10.5));
}

TEST_CASE("Trilinear interpolation reports its Fourier assignment window", "[mesh_interpolation]")
{
    constexpr libewald::GridShape shape{.x = 4, .y = 5, .z = 6};
    const double                  argument = std::numbers::pi / static_cast<double>(shape.x);
    const double                  sinc     = std::sin(argument) / argument;

    const double window =
        libewald::TrilinearMeshInterpolation<>{}.fourier_window({.x = 1, .y = 0, .z = 0}, shape);

    REQUIRE(window == Catch::Approx(sinc * sinc));
}

TEST_CASE("Second-order B-spline interpolation equals trilinear interpolation",
          "[mesh_interpolation]")
{
    const auto                       cell = unit_cell();
    constexpr libewald::GridShape    shape{.x = 5, .y = 6, .z = 7};
    libewald::TensorField<double, 3> positions(1);
    positions(0, 0) = 0.13;
    positions(0, 1) = 0.42;
    positions(0, 2) = 0.77;
    libewald::TensorField<double> sources(1);
    sources(0) = 2.5;
    TestMeshBuffer trilinear_mesh(shape.point_count());
    TestMeshBuffer spline_mesh(shape.point_count());

    libewald::scatter_to_mesh(
        libewald::TrilinearMeshInterpolation<>{}, cell, shape, positions, sources, trilinear_mesh);
    libewald::scatter_to_mesh(
        libewald::BSplineMeshInterpolation<2>{}, cell, shape, positions, sources, spline_mesh);

    for (std::size_t point = 0; point < shape.point_count(); ++point)
    {
        REQUIRE(spline_mesh.real(point) == Catch::Approx(trilinear_mesh.real(point)));
    }
}

TEST_CASE("Cubic B-spline interpolation uses centered periodic weights", "[mesh_interpolation]")
{
    const auto                       cell = unit_cell();
    constexpr libewald::GridShape    shape{.x = 8, .y = 8, .z = 8};
    libewald::TensorField<double, 3> positions(1);
    libewald::TensorField<double>    sources(1);
    sources(0) = 216.0;
    TestMeshBuffer mesh(shape.point_count());

    libewald::scatter_to_mesh(
        libewald::CubicBSplineMeshInterpolation<>{}, cell, shape, positions, sources, mesh);

    double total = 0.0;
    for (std::size_t point = 0; point < mesh.size(); ++point)
    {
        total += mesh.real(point);
    }
    REQUIRE(total == Catch::Approx(sources(0)));
    REQUIRE(mesh.real(0) == Catch::Approx(64.0));
    REQUIRE(mesh.real((7 * shape.y) * shape.z) == Catch::Approx(16.0));
    REQUIRE(mesh.real((7 * shape.y + 7) * shape.z + 7) == Catch::Approx(1.0));
}

TEST_CASE("Cubic B-spline interpolation reports its Fourier assignment window",
          "[mesh_interpolation]")
{
    constexpr libewald::GridShape shape{.x = 7, .y = 8, .z = 9};
    const double                  argument = std::numbers::pi / static_cast<double>(shape.x);
    const double                  sinc     = std::sin(argument) / argument;

    const double window =
        libewald::CubicBSplineMeshInterpolation<>{}.fourier_window({.x = 1, .y = 0, .z = 0}, shape);

    REQUIRE(window == Catch::Approx(sinc * sinc * sinc * sinc));
}

TEST_CASE("Cubic B-spline gather preserves a constant mesh", "[mesh_interpolation]")
{
    const auto                       cell = unit_cell();
    constexpr libewald::GridShape    shape{.x = 5, .y = 6, .z = 7};
    libewald::TensorField<double, 3> positions(2);
    positions(0, 0) = 0.13;
    positions(0, 1) = 0.42;
    positions(0, 2) = 0.77;
    positions(1, 0) = -0.02;
    positions(1, 1) = 1.31;
    positions(1, 2) = 2.54;
    TestMeshBuffer mesh(shape.point_count());
    for (std::size_t point = 0; point < mesh.size(); ++point)
    {
        mesh.real(point) = 3.25;
    }
    libewald::TensorField<double> results(positions.size());

    libewald::gather_from_mesh(libewald::CubicBSplineMeshInterpolation<>{},
                               cell,
                               shape,
                               positions,
                               mesh,
                               results,
                               libewald::SerialExecutor{});

    REQUIRE(results(0) == Catch::Approx(3.25));
    REQUIRE(results(1) == Catch::Approx(3.25));
}

TEST_CASE("Separable B-spline gathers preserve assignment adjointness", "[mesh_interpolation]")
{
    const auto cell = unit_cell();
    // An axis shorter than the stencil exercises repeated periodic indices.
    const libewald::GridShape                     shape{5, 9, 11};
    const libewald::DynamicBSplineInterpolation<> interpolation(GENERATE(1, 2, 3, 4, 5, 6, 7, 8));
    libewald::TensorField<double, 3>              positions(2), sources(2), result(2);
    positions(0, 0) = -0.02;
    positions(0, 1) = 0.41;
    positions(0, 2) = 1.07;
    positions(1, 0) = 0.37;
    positions(1, 1) = 0.81;
    positions(1, 2) = 0.53;
    TestMeshBuffer mesh(3 * shape.point_count()), assigned(mesh.size());
    for (std::size_t p = 0; p < mesh.size(); ++p) mesh.real(p) = std::sin(0.13 * p);
    for (std::size_t p = 0; p < 2; ++p)
        for (std::size_t c = 0; c < 3; ++c) sources(p, c) = 0.2 + 0.1 * p - 0.03 * c;
    libewald::gather_from_mesh(
        interpolation, cell, shape, positions, mesh, result, libewald::SerialExecutor{});
    libewald::scatter_to_mesh(interpolation, cell, shape, positions, sources, assigned);
    double particle_dot{}, mesh_dot{};
    for (std::size_t p = 0; p < 2; ++p)
    {
        libewald::Tensor<double, 3> reference{};
        interpolation.for_each_point(
            cell,
            shape,
            positions[p],
            [&](std::size_t point, double weight)
            {
                for (std::size_t c = 0; c < 3; ++c)
                    reference(c) += weight * mesh.real(c * shape.point_count() + point);
            });
        for (std::size_t c = 0; c < 3; ++c)
        {
            REQUIRE(result(p, c) == Catch::Approx(reference(c)).epsilon(0).margin(2.e-14));
            particle_dot += sources(p, c) * result(p, c);
        }
        libewald::detail::gather_particle<true>(
            interpolation, cell, shape, shape.point_count(), positions[p], mesh, result[p]);
        for (std::size_t c = 0; c < 3; ++c)
            REQUIRE(result(p, c) == Catch::Approx(2 * reference(c)).epsilon(0).margin(4.e-14));
    }
    for (std::size_t p = 0; p < mesh.size(); ++p) mesh_dot += assigned.real(p) * mesh.real(p);
    REQUIRE(particle_dot == Catch::Approx(mesh_dot).epsilon(0).margin(2.e-14));
}

TEST_CASE("Mesh rows preserve padded and interleaved periodic addressing", "[mesh_interpolation]")
{
    using namespace libewald;
    const auto      cell = unit_cell();
    const GridShape shape{2, 3, 5};
    const auto      transform = GENERATE(FftTransform::real, FftTransform::complex);
    const DynamicBSplineInterpolation<> interpolation(GENERATE(1, 5, 8));
    const auto pitch = transform == FftTransform::real ? 2 * (shape.z / 2 + 1) : 2 * shape.z;
    std::vector<double>    storage(3 * shape.x * shape.y * pitch, 0.0);
    SpatialView<double>    mesh(storage.data(), shape, 3, transform);
    TestMeshBuffer         reference(mesh.size());
    TensorField<double, 3> positions(2), sources(2), result(2);
    for (std::size_t p = 0; p < 2; ++p)
        for (std::size_t c = 0; c < 3; ++c)
        {
            positions(p, c) = -0.13 + 0.7 * p + 0.43 * c;
            sources(p, c)   = 0.2 + 0.1 * p - 0.03 * c;
        }
    for (std::size_t p = 0; p < 2; ++p)
    {
        detail::scatter_particle(interpolation,
                                 cell,
                                 shape,
                                 shape.point_count(),
                                 positions[p],
                                 sources[p],
                                 mesh,
                                 detail::AddMeshValue{});
        interpolation.for_each_point(cell,
                                     shape,
                                     positions[p],
                                     [&](std::size_t point, double weight)
                                     {
                                         for (std::size_t c = 0; c < 3; ++c)
                                             reference.real(c * shape.point_count() + point) +=
                                                 weight * sources(p, c);
                                     });
    }
    for (std::size_t i = 0; i < mesh.size(); ++i)
        REQUIRE(mesh.real(i) == Catch::Approx(reference.real(i)).epsilon(0).margin(2.e-14));
    for (std::size_t p = 0; p < 2; ++p)
    {
        detail::gather_particle(
            interpolation, cell, shape, shape.point_count(), positions[p], mesh, result[p]);
        Tensor<double, 3> expected{};
        interpolation.for_each_point(
            cell,
            shape,
            positions[p],
            [&](std::size_t point, double weight)
            {
                for (std::size_t c = 0; c < 3; ++c)
                    expected(c) += weight * reference.real(c * shape.point_count() + point);
            });
        for (std::size_t c = 0; c < 3; ++c)
            REQUIRE(result(p, c) == Catch::Approx(expected(c)).epsilon(0).margin(2.e-14));
    }
}
