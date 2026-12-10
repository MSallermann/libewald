#pragma once

/** @file common.hpp
 * @brief Shared C-API bridge validation helpers.
 */

#include <libewald/detail/c_bridge/import.hpp>

#include "handles.hpp"

namespace libewald::detail::c_api
{
/** Validate that a C tensor's placement matches the selected executor. */
inline void memory(ew_memory_space space, int device, const ew_execution& e)
{
    if (e.backend == EW_OPENMP ? space != EW_HOST_MEMORY
                               : (space != EW_DEVICE_MEMORY || device != e.device_id))
        throw std::invalid_argument("Storage memory space/device does not match executor");
}
}  // namespace libewald::detail::c_api
