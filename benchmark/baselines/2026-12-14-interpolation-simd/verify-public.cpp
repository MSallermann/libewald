#include <iostream>
#include <libewald/ewald/mesh/simd/interpolation.hpp>
#include <libewald/execution/host.hpp>
using namespace libewald;
struct Buffer
{
    using value_type = double;
    std::vector<double> data;
    std::size_t         size() const { return data.size(); }
    void                clear() { std::fill(data.begin(), data.end(), 0.); }
    double&             real(std::size_t i) { return data[i]; }
    const double&       real(std::size_t i) const { return data[i]; }
};
static_assert(BatchedMeshInterpolation<SimdDynamicBSplineInterpolation<double>,
                                       TensorFieldView<const double, 3>,
                                       Buffer,
                                       TensorFieldView<double, 2, 3>>);
int main()
{
    Tensor<double, 3, 3> lattice;
    for (int a = 0; a < 3; ++a) lattice(a, a) = 1.;
    PeriodicCell<double> cell(lattice);
    GridShape            shape{3, 5, 7};
    Buffer               mesh{std::vector<double>(6 * shape.point_count(), 2.)};
    // SoA positions and results, including the public buffer interface.
    std::vector<double>              pv(3 * 37, .9999), rv(6 * 37), sv(6 * 37);
    TensorFieldView<const double, 3> positions(pv.data(), 37, {1, 37});
    TensorFieldView<double, 2, 3>    result(rv.data(), 37, {1, 111, 37});
    TensorFieldView<double, 2, 3>    scalar(sv.data(), 37, {1, 111, 37});
    double                           error = 0;
    for (std::size_t order = 1; order <= 8; ++order)
    {
        gather_from_mesh(SimdDynamicBSplineInterpolation<double>(order),
                         cell,
                         shape,
                         positions,
                         mesh,
                         result,
                         OpenMPExecutor(2));
        gather_from_mesh(DynamicBSplineInterpolation<double>(order),
                         cell,
                         shape,
                         positions,
                         mesh,
                         scalar,
                         OpenMPExecutor(2));
        for (std::size_t j = 0; j < rv.size(); ++j)
            error = std::max(error, std::abs(rv[j] - sv[j]));
    }
    if (error > 1e-13) throw std::runtime_error("public gather");
    std::cout << "public dynamic gather max_abs_error=" << error << '\n';
}
