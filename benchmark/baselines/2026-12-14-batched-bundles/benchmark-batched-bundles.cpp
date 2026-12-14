#include <iomanip>
#include <libewald/ewald/spatial_derivatives.hpp>

#include "benchmark/real_space_simd/multipoles.hpp"
using namespace libewald;
template <class K>
struct Bundle : SpatialDerivativeBundle<K, 2>
{
    using Parent                          = SpatialDerivativeBundle<K, 2>;
    static constexpr auto multipole_order = K::multipole_order;
    explicit Bundle(typename K::scalar_type alpha) : Parent(K(alpha)) {}
    Bundle(typename K::scalar_type alpha, size_t batch) : Parent(K(alpha, batch)) {}
    static size_t vector_width() { return K::vector_width(); }
};
int main()
{
    std::cout << std::setprecision(12)
              << "precision,representation,rank,derivative,stage,sources,batch_size,traversal_"
                 "threads,vector_width,method,seconds,relative_max_error\n";
    const auto run_precision = []<class R>()
    {
        real_space_simd::run<Bundle<CartesianMultipoleKernel<5, 0, R>>,
                             Bundle<SimdCartesianMultipoleKernel<5, 0, R>>>("cartesian", 1024, 1);
        real_space_simd::run<Bundle<SymmetricMultipoleKernel<5, 0, R>>,
                             Bundle<SimdSymmetricMultipoleKernel<5, 0, R>>>("symmetric", 1024, 1);
        real_space_simd::run<Bundle<TesseralMultipoleKernel<5, 0, R>>,
                             Bundle<SimdTesseralMultipoleKernel<5, 0, R>>>("tesseral", 1024, 1);
    };
    run_precision.template operator()<double>();
    run_precision.template operator()<float>();
}
