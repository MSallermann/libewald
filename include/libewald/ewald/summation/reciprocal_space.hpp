#pragma once

/**
 * @file ewald/summation/reciprocal_space.hpp
 * @brief Direct evaluation of the nonzero reciprocal-space Ewald sum.
 */

#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/lattice_vectors.hpp>
#include <libewald/core/periodic_cell.hpp>
#include <libewald/core/reciprocal_batch.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/core/tensor_operations.hpp>
#include <libewald/execution/concepts.hpp>
#include <libewald/execution/memory.hpp>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace libewald
{
namespace summation
{
/// @brief Kernel supplying a prepared Fourier map.
template <class Kernel>
concept ReciprocalSpaceSummationKernel =
    EwaldKernel<Kernel> && std::floating_point<libewald::detail::kernel_scalar_t<Kernel>> &&
    std::same_as<libewald::detail::kernel_scalar_t<Kernel>,
                 typename Kernel::source_type::value_type> &&
    std::same_as<libewald::detail::kernel_scalar_t<Kernel>,
                 typename Kernel::result_type::value_type> &&
    std::same_as<typename Kernel::coordinate_type,
                 Tensor<libewald::detail::kernel_scalar_t<Kernel>, 3>> &&
    libewald::detail::TensorArgument<typename Kernel::source_type> &&
    libewald::detail::TensorArgument<typename Kernel::result_type> &&
    std::floating_point<typename Kernel::source_type::value_type> &&
    std::floating_point<typename Kernel::result_type::value_type> &&
    std::default_initializable<typename Kernel::source_type>;

/// @brief Cartesian dot product used to form reciprocal-space phases.
template <std::floating_point Real, libewald::detail::TensorArgument Position>
LIBEWALD_HOST_DEVICE Real reciprocal_phase(const Tensor<Real, 3>& wavevector,
                                           const Position&        position) noexcept
{
    if constexpr (std::same_as<typename Position::value_type, Real>)
        return tensor_dot(wavevector, position);
    else
    {
        Real phase{};
        for (std::size_t axis = 0; axis < 3; ++axis) phase += wavevector(axis) * position(axis);
        return phase;
    }
}

// A source reduction produces one complex structure factor per wavevector.
// Finish decides whether to store it for several channels or immediately apply
// one kernel. The executor owns the per-worker/per-lane accumulator storage.
template <class Source, class Positions, class Sources, class Finish>
struct StructureFactorReduction
{
    using Real       = typename Source::value_type;
    using value_type = Tensor<Real, 2, Source::size>;
    const Tensor<Real, 3>* wavevectors;
    Positions              positions;
    Sources                sources;
    Finish                 finish;

    LIBEWALD_HOST_DEVICE void accumulate(std::size_t mode,
                                         std::size_t particle,
                                         value_type& value) const
    {
        const Real phase  = reciprocal_phase(wavevectors[mode], positions[particle]);
        const Real cosine = std::cos(phase), sine = std::sin(phase);
        const auto source  = sources[particle];
        const auto offsets = libewald::detail::logical_offsets<0, Source::rank>(source);
        for (std::size_t c = 0; c < Source::size; ++c)
        {
            value(0, c) += source.data()[offsets[c]] * cosine;
            value(1, c) -= source.data()[offsets[c]] * sine;
        }
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t mode, const value_type& value) const
    {
        Source real, imaginary;
        for (std::size_t c = 0; c < Source::size; ++c)
        {
            real.data()[c]      = value(0, c);
            imaginary.data()[c] = value(1, c);
        }
        finish(mode, real, imaginary);
    }
};

template <class Kernel, class Executor>
struct StoreReciprocalMode
{
    typename libewald::execution::Memory<Executor>::template Capture<Kernel> kernel;
    const typename Kernel::coordinate_type*                                  wavevectors;
    SplitComplexOperator<typename Kernel::result_type>*                      modes;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t                         mode,
                                         const typename Kernel::source_type& real,
                                         const typename Kernel::source_type& imaginary) const
    {
        modes[mode] = kernel.prepare_reciprocal_space(wavevectors[mode]).apply(real, imaginary);
    }
};

template <class Source>
struct StoreStructureFactor
{
    SplitComplexOperator<Source>* factors;
    LIBEWALD_HOST_DEVICE void     operator()(std::size_t   mode,
                                             const Source& real,
                                             const Source& imaginary) const
    {
        factors[mode] = {real, imaginary};
    }
};

template <class Kernel, class Executor>
struct ApplyStructureFactor
{
    const SplitComplexOperator<typename Kernel::source_type>* factors;
    StoreReciprocalMode<Kernel, Executor>                     finish;
    LIBEWALD_HOST_DEVICE void                                 operator()(std::size_t mode) const
    {
        finish(mode, factors[mode].real, factors[mode].imaginary);
    }
};

// Direct sums store one complex tensor per mode. Reusable scalar buffers
// transpose these to the same component-major layout used naturally by FFTs.
template <class Source, class Result>
struct ReciprocalBatchWorkspace
{
    using Real = typename Source::value_type;
    std::vector<Real> input, output;
    void              resize(std::size_t count)
    {
        input.resize(2 * Source::size * count);
        output.resize(2 * Result::size * count);
    }
};

template <class Batch, class Source, class Result, class Executor>
void apply_reciprocal_batch(const Batch&                              batch,
                            const SplitComplexOperator<Source>*       factors,
                            SplitComplexOperator<Result>*             modes,
                            std::size_t                               count,
                            ReciprocalBatchWorkspace<Source, Result>& work,
                            const Executor&                           executor)
{
    using Real                                   = typename Source::value_type;
    const auto                             pitch = static_cast<std::ptrdiff_t>(2 * count);
    TensorFieldView<Real, 2, Source::size> input(work.input.data(), count, {2, 1, pitch});
    TensorFieldView<Real, 2, Result::size> output(work.output.data(), count, {2, 1, pitch});
    executor.for_each(count,
                      [&](std::size_t mode)
                      {
                          for (std::size_t c = 0; c < Source::size; ++c)
                          {
                              input(mode, 0, c) = factors[mode].real.data()[c];
                              input(mode, 1, c) = factors[mode].imaginary.data()[c];
                          }
                      });
    constexpr std::size_t chunk = 128;
    executor.for_each(count / chunk + (count % chunk != 0),
                      [&](std::size_t block)
                      {
                          const auto first = block * chunk;
                          batch.apply(first, std::min(chunk, count - first), input, output);
                      });
    executor.for_each(count,
                      [&](std::size_t mode)
                      {
                          for (std::size_t c = 0; c < Result::size; ++c)
                          {
                              modes[mode].real.data()[c]      = output(mode, 0, c);
                              modes[mode].imaginary.data()[c] = output(mode, 1, c);
                          }
                      });
}

template <class Result>
LIBEWALD_HOST_DEVICE void add_reciprocal_mode(const SplitComplexOperator<Result>& mode,
                                              typename Result::value_type         cosine,
                                              typename Result::value_type         sine,
                                              typename Result::value_type*        value)
{
    for (std::size_t c = 0; c < Result::size; ++c)
        value[c] += mode.real.data()[c] * cosine - mode.imaginary.data()[c] * sine;
}

template <class Result, bool Add, class View>
LIBEWALD_HOST_DEVICE void store_reciprocal_projection(View                               result,
                                                      const typename Result::value_type* value,
                                                      typename Result::value_type inverse_volume)
{
    const auto offsets = libewald::detail::logical_offsets<0, Result::rank>(result);
    for (std::size_t c = 0; c < Result::size; ++c)
    {
        if constexpr (Add)
            result.data()[offsets[c]] += inverse_volume * value[c];
        else
            result.data()[offsets[c]] = inverse_volume * value[c];
    }
}

// Each output row owns its complete field. There are no particle fields indexed
// by a worker ID, no scatter atomics, and no global reduction of worker slices.
template <class Result, class Positions, class Results, bool Add>
struct ReciprocalProjection
{
    using value_type = Result;
    using Real       = typename Result::value_type;
    const Tensor<Real, 3>*              wavevectors;
    const SplitComplexOperator<Result>* modes;
    Positions                           positions;
    Results                             results;
    Real                                inverse_volume;

    LIBEWALD_HOST_DEVICE void accumulate(std::size_t target,
                                         std::size_t mode,
                                         value_type& value) const
    {
        const Real phase  = reciprocal_phase(wavevectors[mode], positions[target]);
        const Real cosine = std::cos(phase), sine = std::sin(phase);
        add_reciprocal_mode(modes[mode], cosine, sine, value.data());
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t target, const value_type& value) const
    {
        store_reciprocal_projection<Result, Add>(results[target], value.data(), inverse_volume);
    }
};

template <bool Add,
          class Kernel,
          class Positions,
          class Sources,
          class Results,
          SumExecutionPolicy Executor>
void evaluate_reciprocal(const Kernel&                                       kernel,
                         const typename Kernel::coordinate_type*             wavevectors,
                         std::size_t                                         mode_count,
                         Positions                                           positions,
                         Sources                                             sources,
                         Results                                             results,
                         SplitComplexOperator<typename Kernel::result_type>* modes,
                         libewald::detail::kernel_scalar_t<Kernel>           inverse_volume,
                         const Executor&                                     executor)
{
    if (positions.empty()) return;
    using Finish = StoreReciprocalMode<Kernel, Executor>;
    executor.reduce_sum(
        mode_count,
        positions.size(),
        StructureFactorReduction<typename Kernel::source_type, Positions, Sources, Finish>{
            wavevectors, positions, sources, Finish{kernel, wavevectors, modes}});
    executor.reduce_sum(positions.size(),
                        mode_count,
                        ReciprocalProjection<typename Kernel::result_type, Positions, Results, Add>{
                            wavevectors, modes, positions, results, inverse_volume});
}

}  // namespace summation

}  // namespace libewald
