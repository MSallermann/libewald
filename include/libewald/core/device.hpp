#pragma once

/** @file core/device.hpp
 * @brief Execution-space annotations shared by CPU and CUDA code.
 */

/// @brief Make a numerical function callable on both the host and a CUDA device.
#ifdef __CUDACC__
#define LIBEWALD_HOST_DEVICE __host__ __device__
#else
#define LIBEWALD_HOST_DEVICE
#endif
