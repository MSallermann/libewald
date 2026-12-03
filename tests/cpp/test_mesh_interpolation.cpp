#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <libewald/mesh_interpolation.hpp>
#include <numbers>
#include <vector>

namespace
{
class TestMeshBuffer
{
   public:
    explicit TestMeshBuffer(std::size_t size) : values_(size) {}

    [[nodiscard]] std::size_t   size() const noexcept { return values_.size(); }
    void                        clear() noexcept { std::ranges::fill(values_, 0.0); }
    [[nodiscard]] double&       real(std::size_t index) noexcept { return values_[index]; }
    [[nodiscard]] const double& real(std::size_t index) const noexcept { return values_[index]; }

   private:
    std::vector<double> values_;
};

libewald::PeriodicCell unit_cell()
{
    libewald::PeriodicCell::matrix_type lattice;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        lattice(axis, axis) = 1.0;
    }
    return libewald::PeriodicCell(lattice);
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
        libewald::TrilinearMeshInterpolation{}, cell, shape, positions, sources, mesh);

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

    libewald::gather_from_mesh(
        libewald::TrilinearMeshInterpolation{}, cell, shape, positions, mesh, results);

    REQUIRE(results(0) == Catch::Approx(10.5));
}

TEST_CASE("Trilinear interpolation reports its Fourier assignment window", "[mesh_interpolation]")
{
    constexpr libewald::GridShape shape{.x = 4, .y = 5, .z = 6};
    const double                  argument = std::numbers::pi / static_cast<double>(shape.x);
    const double                  sinc     = std::sin(argument) / argument;

    const double window =
        libewald::TrilinearMeshInterpolation{}.fourier_window({.x = 1, .y = 0, .z = 0}, shape);

    REQUIRE(window == Catch::Approx(sinc * sinc));
}
