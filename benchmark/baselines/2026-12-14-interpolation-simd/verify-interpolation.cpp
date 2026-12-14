#include <iostream>
#include <libewald/ewald/mesh/simd/interpolation.hpp>
#include <libewald/execution/host.hpp>
#include <random>
using namespace libewald;
template <class R, std::size_t Order>
void check()
{
    Tensor<R, 3, 3> lattice;
    lattice(0, 0) = lattice(1, 1) = lattice(2, 2) = R(3);
    lattice(0, 1)                                 = R(.7);
    lattice(2, 0)                                 = R(.2);
    PeriodicCell<R>                                                 cell(lattice);
    BSplineMeshInterpolation<Order, R>                              ordinary;
    SimdBSplineMeshInterpolation<Order, R, MeshSimdAxis::stencil>   s;
    SimdBSplineMeshInterpolation<Order, R, MeshSimdAxis::particles> p;
    double                                                          max_error = 0;
    for (auto shape : {GridShape{2, 3, 2}, GridShape{8, 9, 11}})
    {
        std::vector<R>                    storage(12 * shape.point_count());
        std::mt19937                      gen(37);
        std::uniform_real_distribution<R> u(R(-1), R(1));
        for (auto& x : storage) x = u(gen);
        ComplexView<const R> mesh(storage.data(), storage.size() / 2);
        for (std::size_t n = 0; n < 38; ++n)
        {
            TensorField<R, 3> pos(n);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < 3; ++j) pos(i, j) = i % 7 == 0 ? R(0) : R(6) * u(gen);
            TensorField<R, 2, 3> reference(n);
            detail::submit_mesh_gather(
                ordinary, cell, shape, pos, mesh, reference, SerialExecutor{});
            // Negative particle stride, transposed component axes and padding.
            std::vector<R>           a(17 * (n + 1), R(19)), b = a;
            TensorFieldView<R, 2, 3> av(a.data() + 17 * n, n, {-17, 1, 4});
            TensorFieldView<R, 2, 3> bv(b.data() + 17 * n, n, {-17, 1, 4});
            const std::size_t        first = n > 2 ? 1 : 0, count = n - first;
            s.template gather_batch<false>(cell, shape, pos, mesh, av, first, count);
            p.template gather_batch<false>(cell, shape, pos, mesh, bv, first, count);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < 2; ++j)
                    for (std::size_t k = 0; k < 3; ++k)
                    {
                        const R expected = i < first ? R(19) : reference(i, j, k);
                        max_error        = std::max({max_error,
                                                     std::abs(double(av(i, j, k) - expected)),
                                                     std::abs(double(bv(i, j, k) - expected))});
                    }
            s.template gather_batch<true>(cell, shape, pos, mesh, av, first, count);
            p.template gather_batch<true>(cell, shape, pos, mesh, bv, first, count);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < 2; ++j)
                    for (std::size_t k = 0; k < 3; ++k)
                    {
                        const R expected = i < first ? R(19) : R(2) * reference(i, j, k);
                        max_error        = std::max({max_error,
                                                     std::abs(double(av(i, j, k) - expected)),
                                                     std::abs(double(bv(i, j, k) - expected))});
                    }
            for (std::size_t offset = 0; offset < a.size(); ++offset)
            {
                bool touched = false;
                for (std::size_t i = first; i < n; ++i)
                    for (std::size_t j = 0; j < 2; ++j)
                        for (std::size_t k = 0; k < 3; ++k)
                            touched |= offset == 17 * (n - i) + j + 4 * k;
                if (!touched && (a[offset] != R(19) || b[offset] != R(19)))
                    throw std::runtime_error("guard overwritten");
            }
        }
    }
    if (max_error > (sizeof(R) == 4 ? 2e-6 : 2e-14)) throw std::runtime_error("accuracy");
    std::cout << (sizeof(R) == 4 ? "float" : "double") << ',' << Order << ',' << max_error << '\n';
}
int main()
{
    std::cout << "precision,order,max_abs_error\n";
#define CHECK(O)       \
    check<float, O>(); \
    check<double, O>();
    CHECK(1) CHECK(2) CHECK(3) CHECK(4) CHECK(5) CHECK(6) CHECK(7) CHECK(8)
}
