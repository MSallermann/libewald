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
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/detail/kernel_contraction.hpp>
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
namespace detail
{
template <class Kernel, class Operator, class Source>
concept RealReciprocalOperator = KernelOperatorContractible<Kernel, Operator, Source>;

template <class Kernel, class Operator, class Source>
concept SplitComplexReciprocalOperator =
    SplitComplexOperatorType<Operator> &&
    KernelOperatorContractible<Kernel, split_complex_operator_component_t<Operator>, Source>;

/// @brief Kernel with a reciprocal operator applicable by tensor contraction.
template <class Kernel>
concept ReciprocalSpaceSummationKernel =
    EwaldKernel<Kernel> && std::floating_point<detail::kernel_scalar_t<Kernel>> &&
    std::same_as<detail::kernel_scalar_t<Kernel>, typename Kernel::source_type::value_type> &&
    std::same_as<detail::kernel_scalar_t<Kernel>, typename Kernel::result_type::value_type> &&
    std::same_as<typename Kernel::coordinate_type, Tensor<detail::kernel_scalar_t<Kernel>, 3>> &&
    TensorArgument<typename Kernel::source_type> && TensorArgument<typename Kernel::result_type> &&
    std::floating_point<typename Kernel::source_type::value_type> &&
    std::floating_point<typename Kernel::result_type::value_type> &&
    std::default_initializable<typename Kernel::source_type> &&
    (RealReciprocalOperator<Kernel,
                            typename Kernel::reciprocal_space_operator_type,
                            typename Kernel::source_type> ||
     SplitComplexReciprocalOperator<Kernel,
                                    typename Kernel::reciprocal_space_operator_type,
                                    typename Kernel::source_type>);

/** @brief Apply a purely real reciprocal operator to a complex structure factor. */
template <class Kernel, class Operator, TensorArgument Source>
[[nodiscard]] LIBEWALD_HOST_DEVICE auto apply_reciprocal_operator(const Kernel&   kernel,
                                                                  const Operator& tensor_operator,
                                                                  const Source&   structure_real,
                                                                  const Source& structure_imaginary)
{
    using result_type = typename Kernel::result_type;
    return SplitComplexOperator<result_type>{
        .real      = contract_with_kernel(kernel, tensor_operator, structure_real),
        .imaginary = contract_with_kernel(kernel, tensor_operator, structure_imaginary),
    };
}

/** @brief Apply a split-complex reciprocal operator to a complex structure factor. */
template <class Kernel, SplitComplexOperatorType Operator, TensorArgument Source>
[[nodiscard]] LIBEWALD_HOST_DEVICE auto apply_reciprocal_operator(const Kernel&   kernel,
                                                                  const Operator& tensor_operator,
                                                                  const Source&   structure_real,
                                                                  const Source& structure_imaginary)
{
    using operator_type = std::remove_cvref_t<Operator>;
    using result_type   = typename Kernel::result_type;
    SplitComplexOperator<result_type> result;

    if constexpr (operator_type::has_real_part)
    {
        result.real      = contract_with_kernel(kernel, tensor_operator.real, structure_real);
        result.imaginary = contract_with_kernel(kernel, tensor_operator.real, structure_imaginary);
    }
    if constexpr (operator_type::has_imaginary_part)
    {
        const auto imaginary_imaginary =
            contract_with_kernel(kernel, tensor_operator.imaginary, structure_imaginary);
        const auto imaginary_real =
            contract_with_kernel(kernel, tensor_operator.imaginary, structure_real);
        for (std::size_t component = 0; component < result_type::size; ++component)
        {
            result.real.data()[component] -= imaginary_imaginary.data()[component];
            result.imaginary.data()[component] += imaginary_real.data()[component];
        }
    }
    return result;
}

/// @brief Cartesian dot product used to form reciprocal-space phases.
template <std::floating_point Real, TensorArgument Position>
LIBEWALD_HOST_DEVICE Real reciprocal_phase(const Tensor<Real, 3>& wavevector,
                                           const Position&        position) noexcept
{
    Real phase = 0;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        phase += wavevector(axis) * position(axis);
    }
    return phase;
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
        const auto offsets = logical_offsets<0, Source::rank>(source);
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
    typename ExecutionMemory<Executor>::template Capture<Kernel> kernel;
    const typename Kernel::coordinate_type*                      wavevectors;
    SplitComplexOperator<typename Kernel::result_type>*          modes;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t                         mode,
                                         const typename Kernel::source_type& real,
                                         const typename Kernel::source_type& imaginary) const
    {
        typename Kernel::reciprocal_space_operator_type op;
        kernel.reciprocal_space(wavevectors[mode], kernel_output(op));
        modes[mode] = apply_reciprocal_operator(kernel, op, real, imaginary);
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
    const auto offsets = logical_offsets<0, Result::rank>(result);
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
                         kernel_scalar_t<Kernel>                             inverse_volume,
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

}  // namespace detail

}  // namespace libewald
