#pragma once

/** @file kernels/simd/reciprocal.hpp
 * @brief Optional Highway backend for separable reciprocal maps.
 */
#include <libewald/kernels/simd/separable_operator.hpp>

namespace libewald::kernels
{
/** A real source projection followed by a complex field expansion.
 * Construct from {source_weights, {field_real, field_imaginary}} and return
 * from a kernel's prepare_reciprocal_space to opt into host mode batching.
 * Scalar apply remains available. No real-space SIMD capability is required.
 */
template <class Source, class Result>
using SimdSeparableReciprocalOperator =
    libewald::kernels::simd::SeparableReciprocalOperator<Source, Result>;
}  // namespace libewald::kernels
// Preserve the established application-facing names.
namespace libewald
{
using kernels::SimdSeparableReciprocalOperator;
}  // namespace libewald
