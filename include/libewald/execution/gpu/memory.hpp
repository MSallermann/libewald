#pragma once

/**
 * @file execution/gpu/memory.hpp
 * @brief GPU buffers and GPU execution-algorithm specializations.
 */

#include <algorithm>
#include <cstddef>
#include <libewald/execution/gpu/executor.hpp>
#include <libewald/execution/memory.hpp>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace libewald::execution
{
/**
 * @brief Portable pinned host storage for asynchronous GPU transfers.
 * @tparam T Trivially copyable and trivially destructible element type.
 *
 * Elements are value-initialized or copied from a supplied span. Keep this storage alive and do not
 * read a download destination or change an upload source until its executor completes.
 * Externally allocated or registered pinned host storage may also be passed as spans.
 */
template <class T, class Runtime>
class GpuHostBuffer
{
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
    static_assert(!std::is_const_v<T> && !std::is_volatile_v<T>);
    static_assert(alignof(T) <= 256);

   public:
    /// @brief Stored element type.
    using value_type = T;
    /// @brief Allocate portable pinned host memory and value-initialize count elements.
    explicit GpuHostBuffer(std::size_t count = 0) : size_(count)
    {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("GPU host buffer byte count exceeds size_t");
        if (count == 0) return;
        void* allocation = nullptr;
        Runtime::check(Runtime::host_alloc(&allocation, count * sizeof(T), Runtime::host_portable));
        data_ = static_cast<T*>(allocation);
        try
        {
            std::uninitialized_value_construct_n(data_, count);
        }
        catch (...)
        {
            (void)Runtime::host_free(data_);
            throw;
        }
    }
    /// @brief Copy existing values into pinned storage, without default construction.
    explicit GpuHostBuffer(std::span<const T> values) : size_(values.size())
    {
        if (size_ > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("GPU host buffer byte count exceeds size_t");
        if (size_ == 0) return;
        void* allocation = nullptr;
        Runtime::check(Runtime::host_alloc(&allocation, size_ * sizeof(T), Runtime::host_portable));
        data_ = static_cast<T*>(allocation);
        try
        {
            std::uninitialized_copy(values.begin(), values.end(), data_);
        }
        catch (...)
        {
            (void)Runtime::host_free(data_);
            throw;
        }
    }
    /// @brief Release pinned storage after queued transfers have completed.
    ~GpuHostBuffer()
    {
        if (data_) (void)Runtime::host_free(data_);
    }
    GpuHostBuffer(const GpuHostBuffer&)            = delete;
    GpuHostBuffer& operator=(const GpuHostBuffer&) = delete;
    /// @brief Transfer ownership without moving elements.
    GpuHostBuffer(GpuHostBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0))
    {
    }
    /// @brief Release current storage and take ownership; finish queued uses first.
    GpuHostBuffer& operator=(GpuHostBuffer&& other) noexcept
    {
        if (this != &other)
        {
            if (data_) (void)Runtime::host_free(data_);
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }
    /// @brief Return the underlying pointer for views or explicit transfers.
    [[nodiscard]] T* data() noexcept { return data_; }
    /// @brief Return a read-only pointer in this buffer's memory space.
    [[nodiscard]] const T* data() const noexcept { return data_; }
    /// @brief Return the allocated element count.
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

   private:
    T*          data_ = nullptr;
    std::size_t size_ = 0;
};

template <class T>
struct InitializeDeviceElements
{
    T*                        data;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t index) const { data[index] = T{}; }
};

/**
 * @brief Move-only, value-initialized allocation on an explicitly selected device.
 * @tparam T Trivially copyable/destructible type. Count-based construction additionally
 * requires a device-callable T{}; construction from prepared values does not.
 *
 * Allocation is a synchronous preparation step; all elements have their T{}
 * value when construction returns, matching CPU buffers. Transfers enqueue
 * work without waiting and require pinned host spans. Finish queued uses before
 * destruction or move assignment. Cleanup selects the allocation's device.
 */
template <class T, class Runtime>
class GpuBuffer
{
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
    static_assert(!std::is_const_v<T> && !std::is_volatile_v<T>);
    static_assert(alignof(T) <= 256, "GPU allocation guarantees at least 256-byte alignment");

   public:
    /// @brief Stored element type.
    using value_type = T;
    /// @brief Empty, unbound allocation, suitable for deferred preparation.
    GpuBuffer() = default;
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(DOXYGEN)
    /// @brief Allocate and value-initialize count elements on executor.device(), then wait.
    GpuBuffer(std::size_t count, const GpuExecutor<Runtime>& executor)
        : size_(count), device_(executor.device())
    {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("GPU buffer byte count exceeds size_t");
        if (count == 0) return;
        const GpuDeviceScope<Runtime> scope(device_);
        void*                         allocation = nullptr;
        Runtime::check(Runtime::malloc(&allocation, count * sizeof(T)));
        data_ = static_cast<T*>(allocation);
        try
        {
            executor.for_each(count, InitializeDeviceElements<T>{data_});
            executor.synchronize();
        }
        catch (...)
        {
            free_gpu_allocation<Runtime>(data_, device_);
            throw;
        }
    }
    /// @brief Allocate and copy prepared values, completing the upload before returning.
    /// No default or device constructor is required; T must be trivially copyable.
    GpuBuffer(std::span<const T> values, const GpuExecutor<Runtime>& executor)
        : size_(values.size()), device_(executor.device())
    {
        if (size_ > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("GPU buffer byte count exceeds size_t");
        if (size_ == 0) return;
        const GpuDeviceScope<Runtime> scope(device_);
        GpuHostBuffer<T, Runtime>     staging(values);
        void*                         allocation = nullptr;
        Runtime::check(Runtime::malloc(&allocation, size_ * sizeof(T)));
        data_ = static_cast<T*>(allocation);
        try
        {
            upload_async({staging.data(), staging.size()}, executor);
            executor.synchronize();
        }
        catch (...)
        {
            free_gpu_allocation<Runtime>(data_, device_);
            throw;
        }
    }
#endif
    /// @brief Free storage on its owning device after queued uses have completed.
    ~GpuBuffer() { free_gpu_allocation<Runtime>(data_, device_); }
    GpuBuffer(const GpuBuffer&)            = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;
    /// @brief Transfer ownership and device identity without moving elements.
    GpuBuffer(GpuBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)),
          device_(std::exchange(other.device_, -1))
    {
    }
    /// @brief Release current storage and take ownership; finish queued uses first.
    GpuBuffer& operator=(GpuBuffer&& other) noexcept
    {
        if (this != &other)
        {
            free_gpu_allocation<Runtime>(data_, device_);
            data_   = std::exchange(other.data_, nullptr);
            size_   = std::exchange(other.size_, 0);
            device_ = std::exchange(other.device_, -1);
        }
        return *this;
    }
    /// @brief Return the underlying pointer for views or explicit transfers.
    [[nodiscard]] T* data() noexcept { return data_; }
    /// @brief Return a read-only pointer in this buffer's memory space.
    [[nodiscard]] const T* data() const noexcept { return data_; }
    /// @brief Return the allocated element count.
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    /// @brief Allocation device, or -1 for an unbound empty buffer.
    [[nodiscard]] int device() const noexcept { return device_; }

    /** @brief Enqueue a pinned host-to-device copy; does not wait.
     * @param host Pinned source span of size(). Keep alive and unchanged until completion.
     * @param executor Execution context on the allocation's device.
     */
    void upload_async(std::span<const T> host, const GpuExecutor<Runtime>& executor)
    {
        check_transfer(host.size(), executor);
        if (size_ == 0) return;
        const GpuDeviceScope<Runtime> scope(device_);
        Runtime::require_pinned(host.data());
        Runtime::check(Runtime::copy_async(
            data_, host.data(), size_ * sizeof(T), Runtime::host_to_device, executor.stream()));
    }
    /** @brief Enqueue a device-to-pinned-host copy; does not wait.
     * @param host Pinned destination span of size(). Read only after synchronization.
     * @param executor Execution context on the allocation's device.
     */
    void download_async(std::span<T> host, const GpuExecutor<Runtime>& executor) const
    {
        check_transfer(host.size(), executor);
        if (size_ == 0) return;
        const GpuDeviceScope<Runtime> scope(device_);
        Runtime::require_pinned(host.data());
        Runtime::check(Runtime::copy_async(
            host.data(), data_, size_ * sizeof(T), Runtime::device_to_host, executor.stream()));
    }

   private:
    void check_transfer(std::size_t count, const GpuExecutor<Runtime>& executor) const
    {
        if (count != size_) throw std::invalid_argument("GPU transfer size must match allocation");
        if (device_ != -1 && device_ != executor.device())
            throw std::invalid_argument("GPU buffer and executor devices differ");
    }
    T*          data_   = nullptr;
    std::size_t size_   = 0;
    int         device_ = -1;
};
#if defined(__CUDACC__) || defined(__HIPCC__)
/** @brief GPU memory model for device buffers and kernel captures. */
template <class Runtime>
struct Memory<GpuExecutor<Runtime>>
{
    template <class T>
    using Buffer = GpuBuffer<T, Runtime>;
    template <class T>
    using HostBuffer = GpuHostBuffer<T, Runtime>;
    template <class T>
    using Capture = T;

    template <class T>
    static Buffer<T> allocate(std::size_t count, const GpuExecutor<Runtime>& executor)
    {
        return Buffer<T>(count, executor);
    }

    template <class T>
    static void validate(const Buffer<T>& buffer, const GpuExecutor<Runtime>& executor)
    {
        if (buffer.device() != -1 && buffer.device() != executor.device())
            throw std::invalid_argument("GPU storage and executor devices differ");
    }

    // Preparation owns temporary staging memory, so it must finish the transfer
    // before releasing it. Steady-state caller transfers use the async API.
    template <class T>
    static Buffer<T> upload(const std::vector<T>& values, const GpuExecutor<Runtime>& executor)
    {
        return Buffer<T>(std::span<const T>(values), executor);
    }
};

#endif
}  // namespace libewald::execution
