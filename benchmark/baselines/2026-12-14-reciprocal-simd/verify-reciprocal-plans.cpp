#include <iostream>
#include <libewald/backends/fftw.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/simd/multipole.hpp>
#include <random>
using namespace libewald;
template <class Field>
double error(const Field& a, const Field& b, double factor = 1)
{
    double d = 0, n = 0;
    for (size_t m = 0; m < a.size(); ++m)
        for (size_t c = 0; c < Field::tensor_size; ++c)
        {
            double x = a[m].data()[c], y = factor * b[m].data()[c];
            if (!std::isfinite(x)) throw std::runtime_error("nonfinite");
            d = std::max(d, std::abs(x - y));
            n = std::max(n, std::abs(y));
        }
    return d / std::max(n, 1e-30);
}
template <class Scalar, class Simd>
void check(const char* repr)
{
    using R = typename Scalar::scalar_type;
    using B = SpatialDerivativeBundle<Scalar, 2>;
    using V = SpatialDerivativeBundle<Simd, 2>;
    const Scalar    scalar(R(.7));
    const Simd      simd(R(.7));
    Tensor<R, 3, 3> lattice;
    lattice(0, 0) = lattice(1, 1) = lattice(2, 2) = R(6);
    lattice(0, 1)                                 = R(.4);
    PeriodicCell<R>                                          cell(lattice);
    OpenMPExecutor                                           e(2);
    constexpr size_t                                         n = 7;
    TensorField<R, 3>                                        pos(n);
    detail::field_for_tensor_t<typename Scalar::source_type> src(n);
    detail::field_for_tensor_t<typename Scalar::result_type> a(n), b(n);
    detail::field_for_tensor_t<typename B::result_type>      c(n), d(n);
    std::mt19937                                             gen(37);
    std::uniform_real_distribution<R>                        u(R(-1), R(1));
    for (size_t m = 0; m < n; ++m)
    {
        for (size_t j = 0; j < 3; ++j) pos(m, j) = R(3) + u(gen) * R(2);
        for (size_t j = 0; j < Scalar::source_type::size; ++j) src[m].data()[j] = u(gen);
    }
    typename Scalar::zero_mode_context_type context;
    context.volume = cell.volume();
    const std::vector<FieldKernel<R>> kernels{scalar, simd, B(scalar), V(simd)};
    std::array                        outputs{FieldOutput<R>{a.view(), context},
                                              FieldOutput<R>{b.view(), context},
                                              FieldOutput<R>{c.view(), context},
                                              FieldOutput<R>{d.view(), context}};
    const AllPairsNeighborList        rows(n);
    const double                      tolerance = sizeof(R) == 4 ? 3e-5 : 2e-13;
    for (bool mesh : {false, true})
        for (R cutoff : {R(.01), R(2.5)})
        {
            const auto make = [&]()
            {
                if (mesh)
                    return PreparedPlan<R, OpenMPExecutor, FftwBackend<R>>(
                        cell,
                        ParticleMeshParameters<R>{{6, 6, 6}, cutoff, R(2)},
                        kernels,
                        FftwBackend<R>(1),
                        DynamicBSplineInterpolation<R>(4),
                        e);
                return PreparedPlan<R, OpenMPExecutor, FftwBackend<R>>(
                    cell, EwaldCutoffs<R>{R(2), cutoff}, kernels, e);
            };
            auto plan = make();
            auto work = plan.make_workspace(e);
            plan.evaluate_into(
                pos.view(), src.view(), outputs, work, rows, e, EwaldStage::reciprocal_space);
            double err = std::max(error(a, b), error(c, d));
            if (err > tolerance) throw std::runtime_error("plan accuracy");
            const auto ar = a, cr = c;
            plan.evaluate_into(pos.view(),
                               src.view(),
                               outputs,
                               work,
                               rows,
                               e,
                               EwaldStage::reciprocal_space,
                               WriteMode::add);
            if (std::max(error(b, ar, 2), error(d, cr, 2)) > tolerance)
                throw std::runtime_error("add");
            // Rebuild coefficients after a changed cell, then reuse the rebuilt plan.
            auto changed  = lattice;
            changed(0, 0) = R(6.4);
            plan.update_cell(PeriodicCell<R>(changed), e);
            work = plan.make_workspace(e);
            plan.evaluate_into(
                pos.view(), src.view(), outputs, work, rows, e, EwaldStage::reciprocal_space);
            if (std::max(error(a, b), error(c, d)) > tolerance)
                throw std::runtime_error("cell update");
            std::cout << repr << ',' << (sizeof(R) == 4 ? "float" : "double") << ','
                      << (mesh ? "pme" : "direct") << ',' << cutoff << ',' << err << '\n';
        }
}
int main()
{
    const auto run = []<class R>()
    {
        check<CartesianMultipoleKernel<VERIFY_RANK, 0, R>,
              SimdCartesianMultipoleKernel<VERIFY_RANK, 0, R>>("cartesian");
        check<SymmetricMultipoleKernel<VERIFY_RANK, 0, R>,
              SimdSymmetricMultipoleKernel<VERIFY_RANK, 0, R>>("symmetric");
        check<TesseralMultipoleKernel<VERIFY_RANK, 0, R>,
              SimdTesseralMultipoleKernel<VERIFY_RANK, 0, R>>("tesseral");
    };
    run.template operator()<double>();
    run.template operator()<float>();
}
