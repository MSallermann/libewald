#pragma once

/** @file core/reciprocal_batch.hpp
 * @brief Optional host batching of prepared reciprocal maps across modes.
 */
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor_field.hpp>
#include <optional>
#include <span>

namespace libewald
{
/** A prepared map may provide a batch implementation across Fourier modes.
 * prepare_batch receives one map and real scale per mode. It owns any copied
 * coefficients; caller storage need not survive. Zero scale marks an inactive
 * mode, whose input must not affect its exactly zero output.
 *
 * apply(first, count, input, output) overwrites that mode range. Views have
 * axes (complex part, flattened tensor component), with real part zero and
 * imaginary part one. Arbitrary valid positive or negative strides and tails
 * are supported; input/output must not alias. Views span the complete mode set.
 * The batch is immutable and disjoint output ranges can be applied concurrently.
 * No SIMD type crosses this interface. Preparation may allocate; apply must not
 * allocate or throw for valid inputs, including count zero.
 */
template <class Operator>
concept BatchedReciprocalOperator = requires(
    std::span<const Operator>                                   operators,
    std::span<const typename Operator::source_type::value_type> scales,
    TensorFieldView<const typename Operator::source_type::value_type,
                    2,
                    Operator::source_type::size>                input,
    TensorFieldView<typename Operator::result_type::value_type, 2, Operator::result_type::size>
                output,
    std::size_t first,
    std::size_t count) {
    {
        std::declval<const decltype(Operator::prepare_batch(operators, scales))&>().apply(
            first, count, input, output)
    } -> std::same_as<void>;
};

namespace detail
{
template <class Operator, bool Enabled>
struct ReciprocalBatchStorage
{
};

template <class Operator>
struct ReciprocalBatchStorage<Operator, true>
{
    using Real  = typename Operator::source_type::value_type;
    using Batch = decltype(Operator::prepare_batch(std::declval<std::span<const Operator>>(),
                                                   std::declval<std::span<const Real>>()));
    std::optional<Batch> batch;
};
}  // namespace detail
}  // namespace libewald
