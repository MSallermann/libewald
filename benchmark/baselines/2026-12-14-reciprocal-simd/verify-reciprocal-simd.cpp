#include <cmath>
#include <iostream>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/kernels/simd/coulomb_potential.hpp>
#include <libewald/kernels/simd/multipole.hpp>
#include <random>
using namespace libewald;
template <class R, size_t C>
struct Storage
{
    std::vector<R>           memory;
    TensorFieldView<R, 2, C> view;
    Storage(size_t n, int layout)
        : memory(2 * C * (n + 7) + 10, R(12345)), view(memory.data() + 1, n, strides(n, layout))
    {
        if (layout == 3)
            view = TensorFieldView<R, 2, C>(
                memory.data() + 1 + (n ? 2 * (n - 1) : 0), n, strides(n, layout));
    }
    static auto strides(size_t n, int layout) -> typename TensorFieldView<R, 2, C>::strides_type
    {
        auto p = std::ptrdiff_t(n + 7);
        if (layout == 0) return {1, ptrdiff_t(C) * p, p};
        if (layout == 1) return {2, 1, 2 * p};
        if (layout == 2) return {ptrdiff_t(2 * C), ptrdiff_t(C), 1};
        return {-2, 1, 2 * p};
    }
    void padding() const
    {
        std::vector<bool> used(memory.size());
        for (size_t m = 0; m < view.size(); ++m)
            for (size_t c = 0; c < C; ++c)
                for (size_t p = 0; p < 2; ++p) used[&view(m, p, c) - memory.data()] = true;
        for (size_t i = 0; i < used.size(); ++i)
            if (!used[i] && memory[i] != R(12345)) throw std::runtime_error("padding overwritten");
    }
};
template <class Scalar, class Simd>
void check(const char* repr)
{
    using R  = typename Scalar::source_type::value_type;
    using Op = detail::prepared_reciprocal_operator_t<Simd>;
    static_assert(BatchedReciprocalOperator<Op>);
    Scalar                            scalar{typename Scalar::coordinate_type::value_type(.7)};
    Simd                              simd{typename Simd::coordinate_type::value_type(.7)};
    std::mt19937                      gen(2026);
    std::uniform_real_distribution<R> u(R(-1), R(1));
    double                            error = 0, norm = 0;
    for (size_t n = 0; n <= 37; ++n)
    {
        std::vector<Op>                                             ops;
        std::vector<detail::prepared_reciprocal_operator_t<Scalar>> refs;
        std::vector<R>                                              scales(n);
        for (size_t m = 0; m < n; ++m)
        {
            typename Scalar::coordinate_type k;
            k(0) = m % 3 == 0 ? R(0) : R(.4) + u(gen);
            k(1) = R(.7) + u(gen);
            k(2) = R(1.2) + u(gen);
            ops.push_back(simd.prepare_reciprocal_space(k));
            refs.push_back(scalar.prepare_reciprocal_space(k));
            scales[m] = (n % 3 == 0 || m % 5 == 0) ? R(0) : u(gen);
        }
        const auto batch = Op::prepare_batch(ops, scales);
        for (int layout = 0; layout < 4; ++layout)
        {
            Storage<R, Scalar::source_type::size> in(n, layout);
            Storage<R, Scalar::result_type::size> out(n, 3 - layout);
            for (size_t m = 0; m < n; ++m)
                for (size_t c = 0; c < Scalar::source_type::size; ++c)
                    for (size_t p = 0; p < 2; ++p)
                        in.view(m, p, c) =
                            scales[m] == 0 ? std::numeric_limits<R>::quiet_NaN() : u(gen);
            batch.apply(n, 0, in.view, out.view);
            for (size_t first = 0; first < n;)
            {
                const auto count = std::min(n - first, size_t(1 + (first % 11)));
                batch.apply(first, count, in.view, out.view);
                first += count;
            }
            for (size_t m = 0; m < n; ++m)
            {
                typename Scalar::source_type sr, si;
                for (size_t c = 0; c < Scalar::source_type::size; ++c)
                {
                    sr.data()[c] = in.view(m, 0, c);
                    si.data()[c] = in.view(m, 1, c);
                }
                SplitComplexOperator<typename Scalar::result_type> expected{};
                if (scales[m] != 0) expected = refs[m].apply(sr, si);
                for (size_t c = 0; c < Scalar::result_type::size; ++c)
                    for (size_t p = 0; p < 2; ++p)
                    {
                        auto want = scales[m] * (p == 0 ? expected.real.data()[c]
                                                        : expected.imaginary.data()[c]);
                        auto got  = out.view(m, p, c);
                        if (!std::isfinite(got)) throw std::runtime_error("nonfinite");
                        if (scales[m] == 0 && got != 0) throw std::runtime_error("inactive");
                        error = std::max(error, std::abs(double(got - want)));
                        norm  = std::max(norm, std::abs(double(want)));
                    }
            }
            out.padding();
            in.padding();
        }
    }
    std::cout << repr << ',' << (sizeof(R) == 4 ? "float" : "double") << ','
              << error / std::max(norm, 1e-30) << '\n';
    if (error / std::max(norm, 1e-30) > (sizeof(R) == 4 ? 2e-5 : 1e-13))
        throw std::runtime_error("accuracy");
}
template <class K>
struct Bundle : SpatialDerivativeBundle<K, 2>
{
    explicit Bundle(typename K::scalar_type a) : SpatialDerivativeBundle<K, 2>(K(a)) {};
};
int main()
{
    [&]<class R>()
    {
        check<CartesianMultipoleKernel<VERIFY_RANK, 1, R>,
              SimdCartesianMultipoleKernel<VERIFY_RANK, 1, R>>("cartesian");
        check<SymmetricMultipoleKernel<VERIFY_RANK, 1, R>,
              SimdSymmetricMultipoleKernel<VERIFY_RANK, 1, R>>("symmetric");
        check<TesseralMultipoleKernel<VERIFY_RANK, 1, R>,
              SimdTesseralMultipoleKernel<VERIFY_RANK, 1, R>>("tesseral");
        check<Bundle<CartesianMultipoleKernel<VERIFY_RANK, 1, R>>,
              Bundle<SimdCartesianMultipoleKernel<VERIFY_RANK, 1, R>>>("cartesian_bundle");
        check<Bundle<SymmetricMultipoleKernel<VERIFY_RANK, 1, R>>,
              Bundle<SimdSymmetricMultipoleKernel<VERIFY_RANK, 1, R>>>("symmetric_bundle");
        check<Bundle<TesseralMultipoleKernel<VERIFY_RANK, 1, R>>,
              Bundle<SimdTesseralMultipoleKernel<VERIFY_RANK, 1, R>>>("tesseral_bundle");
        check<CoulombPotentialKernel<R>, SimdCoulombPotentialKernel<R>>("coulomb");
    }.template operator()<float>();
    [&]<class R>()
    {
        check<CartesianMultipoleKernel<VERIFY_RANK, 1, R>,
              SimdCartesianMultipoleKernel<VERIFY_RANK, 1, R>>("cartesian");
        check<SymmetricMultipoleKernel<VERIFY_RANK, 1, R>,
              SimdSymmetricMultipoleKernel<VERIFY_RANK, 1, R>>("symmetric");
        check<TesseralMultipoleKernel<VERIFY_RANK, 1, R>,
              SimdTesseralMultipoleKernel<VERIFY_RANK, 1, R>>("tesseral");
        check<Bundle<CartesianMultipoleKernel<VERIFY_RANK, 1, R>>,
              Bundle<SimdCartesianMultipoleKernel<VERIFY_RANK, 1, R>>>("cartesian_bundle");
        check<Bundle<SymmetricMultipoleKernel<VERIFY_RANK, 1, R>>,
              Bundle<SimdSymmetricMultipoleKernel<VERIFY_RANK, 1, R>>>("symmetric_bundle");
        check<Bundle<TesseralMultipoleKernel<VERIFY_RANK, 1, R>>,
              Bundle<SimdTesseralMultipoleKernel<VERIFY_RANK, 1, R>>>("tesseral_bundle");
        check<CoulombPotentialKernel<R>, SimdCoulombPotentialKernel<R>>("coulomb");
    }.template operator()<double>();
}
