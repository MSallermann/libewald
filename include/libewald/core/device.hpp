#pragma once

/** @file core/device.hpp
 * @brief Execution-space annotations shared by CPU, CUDA and HIP code.
 */

/// @brief Make a numerical function callable on both the host and a GPU device.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define LIBEWALD_HOST_DEVICE __host__ __device__
#else
#define LIBEWALD_HOST_DEVICE
#endif
