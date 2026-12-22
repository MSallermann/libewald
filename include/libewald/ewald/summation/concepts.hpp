#pragma once

/** @file ewald/summation/concepts.hpp
 * @brief Concepts shared by the prepared Ewald contribution stages.
 */

#include <libewald/ewald/summation/real_space.hpp>
#include <libewald/ewald/summation/reciprocal_space.hpp>
#include <libewald/ewald/summation/self_correction.hpp>
#include <libewald/ewald/summation/zero_mode.hpp>

namespace libewald::summation
{
/** @brief Kernel accepted by every contribution of a complete Ewald evaluation. */
template <class Kernel>
concept EwaldSummationKernel =
    RealSpaceSummationKernel<Kernel> && ReciprocalSpaceSummationKernel<Kernel> &&
    SelfCorrectionKernel<Kernel> && ZeroModeKernel<Kernel>;
}  // namespace libewald::summation
