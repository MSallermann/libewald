#pragma once

/** @file execution/gpu/runtime.hpp
 * @brief Device ownership shared by the CUDA and HIP adapters.
 *
 * Runtime is a compile-time policy: calls resolve directly to the vendor API,
 * without virtual dispatch or a runtime backend switch in numerical kernels.
 */
namespace libewald::execution
{
/** @brief Select an allocation/stream's device and restore the caller's device.
 * Restoration is best-effort during destruction; explicit operations report
 * errors through Runtime::check instead of throwing from a destructor.
 */
template <class Runtime>
class GpuDeviceScope
{
   public:
    explicit GpuDeviceScope(int device)
    {
        Runtime::check(Runtime::get_device(&previous_));
        changed_ = previous_ != device;
        if (changed_) Runtime::check(Runtime::set_device(device));
    }
    ~GpuDeviceScope()
    {
        if (changed_) (void)Runtime::set_device(previous_);
    }
    GpuDeviceScope(const GpuDeviceScope&)            = delete;
    GpuDeviceScope& operator=(const GpuDeviceScope&) = delete;

   private:
    int  previous_ = 0;
    bool changed_  = false;
};

/// @brief Release storage on its owning device without throwing during cleanup.
template <class Runtime>
void free_gpu_allocation(void* pointer, int device) noexcept
{
    if (!pointer) return;
    int previous = 0;
    if (Runtime::get_device(&previous) != Runtime::success) return;
    if (previous != device && Runtime::set_device(device) != Runtime::success) return;
    (void)Runtime::free(pointer);
    if (previous != device) (void)Runtime::set_device(previous);
}
}  // namespace libewald::execution
