#include <cmath>
#include <iomanip>
#include <iostream>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/ewald/summation/real_space.hpp>
#include <libewald/kernels/simd/multipole.hpp>
#include <random>
using namespace libewald;

template <class Tensor>
struct Storage
{
    using R                              = typename Tensor::value_type;
    using View                           = detail::field_view_for_tensor_t<Tensor>;
    static constexpr size_t     capacity = 37, pitch = 43;
    std::vector<R>              memory;
    typename View::strides_type strides{};
    Storage() : memory(Tensor::size * pitch + 2, R(12345))
    {
        strides[0] = 1;
        size_t s   = pitch;
        for (size_t a = Tensor::rank; a-- > 0;)
        {
            strides[a + 1] = s;
            s *= Tensor::extents[a];
        }
    }
    View view(size_t n) { return View(memory.data() + 1, n, strides); }
    void check_padding(size_t n)
    {
        for (size_t c = 0; c < Tensor::size; ++c)
            for (size_t i = n; i < pitch; ++i)
                if (memory[1 + c * pitch + i] != R(12345)) throw std::runtime_error("overrun");
        if (memory.front() != R(12345) || memory.back() != R(12345))
            throw std::runtime_error("guard");
    }
};

template <template <size_t, size_t, class> class Scalar,
          template <size_t, size_t, class> class Simd,
          size_t M,
          size_t F,
          class R,
          size_t N>
void check(const char* repr)
{
    using K   = SpatialDerivativeBundle<Scalar<M, F, R>, N>;
    using V   = SpatialDerivativeBundle<Simd<M, F, R>, N>;
    using Ref = SpatialDerivativeBundle<Scalar<M, F, long double>, N>;
    static_assert(BatchedRealSpaceKernel<V>);
    Storage<typename K::coordinate_type> rs;
    Storage<typename K::source_type>     qs;
    std::mt19937                         rng(100 + M + F);
    std::uniform_real_distribution<R>    u(R(-1), R(1));
    auto                                 r  = rs.view(37);
    auto                                 q  = qs.view(37);
    const auto                           qc = detail::simd::component_spans(q);
    for (size_t i = 0; i < 37; ++i)
    {
        for (size_t a = 0; a < 3; ++a) r(i, a) = R(.2) + u(rng) * R(2);
        for (auto c : qc) c[i] = u(rng);
    }
    long double error = 0, scalar_error = 0, ref_error = 0, norm = 0, pair_error = 0;
    for (bool raw : {false, true})
        for (bool electric : {false, true})
        {
            if (F == 0 && electric) continue;
            MultipoleOptions options;
            if (raw) options.source_convention = MultipoleKernelConvention::raw_derivative;
            if (electric) options.result_convention = MultipoleResultConvention::electric_field;
            const K   scalar{Scalar<M, F, R>(R(.7), options)};
            const V   simd{Simd<M, F, R>(R(.7), 32, options)};
            const Ref reference{Scalar<M, F, long double>((long double)R(.7), options)};
            for (size_t n = 0; n <= 37; ++n)
            {
                Storage<typename K::result_type> os;
                auto                             out = os.view(n);
                auto                             oc  = detail::simd::component_spans(out);
                simd.evaluate_real_space_batch(rs.view(n), qs.view(n), out);
                for (size_t i = 0; i < n; ++i)
                {
                    typename K::coordinate_type   p;
                    typename Ref::coordinate_type pr;
                    typename Ref::source_type     qr;
                    for (size_t a = 0; a < 3; ++a)
                    {
                        p(a)  = r(i, a);
                        pr(a) = r(i, a);
                    }
                    for (size_t c = 0; c < qc.size(); ++c) qr.data()[c] = qc[c][i];
                    const auto  expected    = scalar.evaluate_real_space(p, q[i]);
                    const auto  high        = reference.evaluate_real_space(pr, qr);
                    long double local_error = 0, local_norm = 0;
                    for (size_t c = 0; c < oc.size(); ++c)
                    {
                        const long double v = oc[c][i], s = expected.data()[c], h = high.data()[c];
                        if (!std::isfinite(v)) throw std::runtime_error("nonfinite");
                        local_error  = std::max(local_error, std::abs(v - s));
                        local_norm   = std::max(local_norm, std::abs(h));
                        error        = std::max(error, std::abs(v - s));
                        norm         = std::max(norm, std::abs(h));
                        scalar_error = std::max(scalar_error, std::abs(s - h));
                        ref_error    = std::max(ref_error, std::abs(v - h));
                    }
                    pair_error = std::max(pair_error, local_error / std::max(local_norm, 1e-30L));
                }
                os.check_padding(n);
            }
        }
    const auto scale = std::max(norm, 1e-30L);
    std::cout << repr << ',' << M << ',' << F << ',' << N << ','
              << (sizeof(R) == 4 ? "float" : "double") << ',' << error / scale << ','
              << scalar_error / scale << ',' << ref_error / scale << ',' << pair_error << '\n';
    if (error / scale > (sizeof(R) == 4 ? 3e-5L : 1e-13L)) throw std::runtime_error("accuracy");
}

int main()
{
    [&]<size_t... N>(std::index_sequence<N...>)
    {
        const auto run = []<size_t Order>()
        {
            const auto precision = []<class R>()
            {
                const auto base = []<size_t F>()
                {
                    check<CartesianMultipoleKernel,
                          SimdCartesianMultipoleKernel,
                          VERIFY_RANK,
                          F,
                          R,
                          Order>("cartesian");
                    check<SymmetricMultipoleKernel,
                          SimdSymmetricMultipoleKernel,
                          VERIFY_RANK,
                          F,
                          R,
                          Order>("symmetric");
                    check<TesseralMultipoleKernel,
                          SimdTesseralMultipoleKernel,
                          VERIFY_RANK,
                          F,
                          R,
                          Order>("tesseral");
                };
                base.template operator()<0>();
                base.template operator()<1>();
            };
            precision.template operator()<float>();
            precision.template operator()<double>();
        };
        (run.template operator()<N>(), ...);
    }(std::make_index_sequence<3>{});
}
