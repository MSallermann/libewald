#pragma once

#include <hwy/highway.h>

#include <array>
#include <libewald/core/tensor_field.hpp>

namespace libewald::kernels::simd
{
namespace hn = hwy::HWY_NAMESPACE;

// Borrow all logical components, retaining padding and component strides.
template <class View>
auto component_spans(View view)
{
    const auto component = [&](std::size_t linear)
    {
        std::array<std::size_t, View::rank> indices{};
        for (std::size_t axis = View::rank; axis-- > 0;)
        {
            indices[axis] = linear % View::extents[axis];
            linear /= View::extents[axis];
        }
        return [&]<std::size_t... I>(std::index_sequence<I...>)
        { return view.component(indices[I]...); }(std::make_index_sequence<View::rank>{});
    };
    std::array<decltype(component(0)), View::tensor_size> result;
    for (std::size_t i = 0; i < result.size(); ++i) result[i] = component(i);
    return result;
}

// Scalar backing storage permits arrays of intermediates even on targets whose
// vector types are sizeless. No SIMD value is stored inside a Tensor.
template <std::size_t Components, class D>
class VectorScratch
{
    using Real                                   = hn::TFromD<D>;
    static constexpr std::size_t          stride = hn::MaxLanes(D{});
    std::array<Real, Components * stride> values_;

   public:
    HWY_INLINE auto load(std::size_t component) const
    {
        return hn::LoadU(D{}, values_.data() + component * stride);
    }
    HWY_INLINE void store(std::size_t component, hn::Vec<D> value)
    {
        hn::StoreU(value, D{}, values_.data() + component * stride);
    }
};
}  // namespace libewald::kernels::simd
