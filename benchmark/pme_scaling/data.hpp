#pragma once
// Reproducible, physically equivalent sources for the three representations.
#include <array>
#include <cmath>
#include <libewald/core.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <random>

#include "options.hpp"
namespace pme_scaling
{
using PositionField = libewald::TensorField<double, 3>;
enum class Representation
{
    cartesian,
    symmetric,
    tesseral
};
inline const char* name(Representation r)
{
    return r == Representation::cartesian   ? "cartesian"
           : r == Representation::symmetric ? "symmetric"
                                            : "tesseral";
}
template <std::size_t Rank>
struct MultipoleData
{
    using CartesianKernel = libewald::CartesianMultipoleKernel<Rank, 1>;
    using SymmetricKernel = libewald::SymmetricMultipoleKernel<Rank, 1>;
    using TesseralKernel  = libewald::TesseralMultipoleKernel<Rank, 1>;
    using CartesianField =
        libewald::detail::field_for_tensor_t<typename CartesianKernel::source_type>;
    using SymmetricField =
        libewald::detail::field_for_tensor_t<typename SymmetricKernel::source_type>;
    using TesseralField =
        libewald::detail::field_for_tensor_t<typename TesseralKernel::source_type>;

    explicit MultipoleData(std::size_t count)
        : positions(count),
          cartesian_sources(count),
          symmetric_sources(count),
          tesseral_sources(count)
    {
    }

    PositionField  positions;
    CartesianField cartesian_sources;
    SymmetricField symmetric_sources;
    TesseralField  tesseral_sources;
};

template <std::size_t Rank>
MultipoleData<Rank> make_data(std::size_t count, double cell_length)
{
    MultipoleData<Rank>              data(count);
    std::mt19937_64                  generator(seed + Rank);
    std::normal_distribution<double> moment_distribution;

    const auto   side    = static_cast<std::size_t>(std::ceil(std::cbrt(count)));
    const double spacing = cell_length / side;
    std::uniform_real_distribution<double> jitter(-0.2, 0.2);
    for (std::size_t particle = 0; particle < count; ++particle)
    {
        std::size_t index = particle;
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            data.positions(particle, axis) = (index % side + 0.5 + jitter(generator)) * spacing;
            index /= side;
        }
        auto   tesseral = data.tesseral_sources[particle];
        double norm     = 0.0;
        for (std::size_t component = 0; component < decltype(tesseral)::size; ++component)
        {
            tesseral.data()[component] = moment_distribution(generator);
            norm += tesseral.data()[component] * tesseral.data()[component];
        }
        const double scale = 1.0 / std::sqrt(norm);
        for (std::size_t component = 0; component < decltype(tesseral)::size; ++component)
            tesseral.data()[component] *= scale;

        const auto full   = libewald::multipole::expand_tesseral<Rank>(tesseral);
        const auto packed = libewald::multipole::pack_symmetric<Rank>(full);
        for (std::size_t component = 0; component < decltype(full)::size; ++component)
            data.cartesian_sources[particle].data()[component] = full.data()[component];
        for (std::size_t component = 0; component < decltype(packed)::size; ++component)
            data.symmetric_sources[particle].data()[component] = packed.data()[component];
    }
    if constexpr (Rank == 0)
    {
        double mean = 0;
        for (std::size_t i = 0; i < count; ++i) mean += data.tesseral_sources[i].data()[0];
        mean /= count;
        for (std::size_t i = 0; i < count; ++i)
        {
            const double q                      = data.tesseral_sources[i].data()[0] - mean;
            data.tesseral_sources[i].data()[0]  = q;
            data.symmetric_sources[i].data()[0] = q;
            data.cartesian_sources[i].data()[0] = q;
        }
    }
    return data;
}

template <std::size_t Rank, Representation RepresentationValue>
const auto& source_for(const MultipoleData<Rank>& data)
{
    if constexpr (RepresentationValue == Representation::cartesian)
        return data.cartesian_sources;
    else if constexpr (RepresentationValue == Representation::symmetric)
        return data.symmetric_sources;
    else
        return data.tesseral_sources;
}

template <std::size_t Rank, Representation RepresentationValue, class Real>
using KernelFor =
    std::conditional_t<RepresentationValue == Representation::cartesian,
                       libewald::CartesianMultipoleKernel<Rank, 0, Real>,
                       std::conditional_t<RepresentationValue == Representation::symmetric,
                                          libewald::SymmetricMultipoleKernel<Rank, 0, Real>,
                                          libewald::TesseralMultipoleKernel<Rank, 0, Real>>>;

}  // namespace pme_scaling
