#pragma once

/** @file execution/cuda_algorithms.hpp
 * @brief Cuda scatter, prefix scan and movement checks using shared GPU algorithms.
 */
#include <libewald/execution/cuda_memory.hpp>

// Load the vendor runtime before parsing shared device kernels.
#include <libewald/execution/gpu/algorithms.hpp>
