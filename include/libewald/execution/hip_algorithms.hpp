#pragma once

/** @file execution/hip_algorithms.hpp
 * @brief Hip scatter, prefix scan and movement checks using shared GPU algorithms.
 */
#include <libewald/execution/hip_memory.hpp>

// Load the vendor runtime before parsing shared device kernels.
#include <libewald/execution/gpu/algorithms.hpp>
