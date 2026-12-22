#pragma once

/** @file execution/gpu/executor.hpp
 * @brief GPU stream execution policy and kernel-launch support.
 */

#include <algorithm>
#include <cstddef>
#include <libewald/execution/concepts.hpp>
#include <libewald/execution/gpu/runtime.hpp>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace libewald::execution
{
#if defined(__CUDACC__) || defined(__HIPCC__)
/// @brief Shuffle within a native warp/wave; both backends participate with all lanes.
template <unsigned Width, class T>
__device__ T gpu_shuffle_down(T value, unsigned offset)
{
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_down(value, offset, Width);
#else
    return __shfl_down_sync(0xffffffff, value, offset, Width);
#endif
}

/// @brief Grid-stride invocation with the ordinary capture embedded in kernel arguments.
template <class Callback>
__global__ void gpu_for_each(std::size_t count, Callback callback)
{
    const std::size_t step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += step)
        callback(index);
}

/// @brief Same indexed work with an oversized capture held in device scratch.
template <class Callback>
__global__ void gpu_for_each_indirect(std::size_t count, const Callback* callback)
{
    const std::size_t step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += step)
        (*callback)(index);
}

/// @brief One native warp/wave owns each row, keeping tensor accumulators lane-local.
template <unsigned Width, SumReductionTask Task>
__global__ void gpu_reduce_sum(std::size_t rows, std::size_t terms, Task task)
{
    using Value                 = typename Task::value_type;
    constexpr unsigned width    = Width;
    const unsigned     lane     = threadIdx.x % width;
    const std::size_t  row_step = static_cast<std::size_t>(gridDim.x) * (blockDim.x / width);
    // One whole warp owns a row, so all lanes reach every shuffle together.
    // Lane-local arrays avoid shared-memory growth for high-rank tensor fields.
    for (std::size_t row =
             static_cast<std::size_t>(blockIdx.x) * (blockDim.x / width) + threadIdx.x / width;
         row < rows;
         row += row_step)
    {
        Value value{};
        for (std::size_t term = lane; term < terms; term += width)
            task.accumulate(row, term, value);
        for (unsigned offset = width / 2; offset != 0; offset /= 2)
            for (std::size_t component = 0; component < Value::size; ++component)
                value.data()[component] += gpu_shuffle_down<Width>(value.data()[component], offset);
        if (lane == 0) task.store(row, value);
    }
}

/// @brief Native-width reduction with an indirect, oversized task capture.
template <unsigned Width, SumReductionTask Task>
__global__ void gpu_reduce_sum_indirect(std::size_t rows, std::size_t terms, const Task* task)
{
    using Value                 = typename Task::value_type;
    constexpr unsigned width    = Width;
    const unsigned     lane     = threadIdx.x % width;
    const std::size_t  row_step = static_cast<std::size_t>(gridDim.x) * (blockDim.x / width);
    // One whole warp owns a row, so all lanes reach every shuffle together.
    for (std::size_t row =
             static_cast<std::size_t>(blockIdx.x) * (blockDim.x / width) + threadIdx.x / width;
         row < rows;
         row += row_step)
    {
        Value value{};
        for (std::size_t term = lane; term < terms; term += width)
            task->accumulate(row, term, value);
        for (unsigned offset = width / 2; offset != 0; offset /= 2)
            for (std::size_t component = 0; component < Value::size; ++component)
                value.data()[component] += gpu_shuffle_down<Width>(value.data()[component], offset);
        if (lane == 0) task->store(row, value);
    }
}
#endif

/**
 * @brief Submit indexed callbacks on an explicit GPU device and borrowed stream.
 *
 * Implements ExecutionPolicy, with callback(index) and synchronize(). Operations
 * select device() and restore the caller's current device. A borrowed stream must
 * belong to this device and outlive submitted work; nullptr selects that device's
 * default stream. Callbacks and referenced storage must be valid on the device.
 *
 * Construction caches Runtime::max_grid_x. Launches use the number of blocks
 * needed to cover the work, capped at that device limit; grid-stride loops cover
 * any remaining work. This is a hardware bound, not an occupancy tuning policy.
 * Ordinary callbacks are passed directly in the kernel launch. Oversized
 * callbacks are copied to stream-ordered device scratch and passed indirectly;
 * this avoids GPU's backend kernel-parameter limit without synchronizing.
 */
template <class Runtime>
class GpuExecutor
{
   public:
    /// @brief Select a device explicitly and borrow a stream belonging to it.
    explicit GpuExecutor(int device, typename Runtime::stream_type stream = nullptr)
        : device_(device), stream_(stream)
    {
        if (device < 0) throw std::invalid_argument("GPU device index must be nonnegative");
        const GpuDeviceScope<Runtime> scope(device_);
        unsigned                      flags = 0;
        Runtime::check(Runtime::stream_flags(stream_, &flags));
        int max_grid_blocks = 0;
        Runtime::check(Runtime::get_attribute(&max_grid_blocks, Runtime::max_grid_x, device_));
        max_grid_blocks_ = static_cast<unsigned>(max_grid_blocks);
        warp_width_      = Runtime::warp_width(device_);
        if (warp_width_ != 32 && warp_width_ != 64)
            throw std::invalid_argument("Unsupported GPU warp/wave width");
    }

    /// @brief Return the selected GPU device ordinal.
    [[nodiscard]] int device() const noexcept { return device_; }

    /// @brief Native device warp/wave width used to specialize reductions.
    [[nodiscard]] unsigned warp_size() const noexcept { return warp_width_; }

    /// @brief Choose a compile-time native width for a cooperative task's partitioning.
    template <class Callback>
    void dispatch_reduction_width(Callback&& callback) const
    {
        if constexpr (Runtime::static_warp_width != 0)
            callback(std::integral_constant<std::size_t, Runtime::static_warp_width>{});
        else
        {
            if (warp_width_ == 32)
                callback(std::integral_constant<std::size_t, 32>{});
            else
                callback(std::integral_constant<std::size_t, 64>{});
        }
    }

    /// @brief Return the borrowed stream for transfers and external GPU work.
    [[nodiscard]] typename Runtime::stream_type stream() const noexcept { return stream_; }

    /// @brief Wait for queued operations and report asynchronous execution errors.
    void synchronize() const
    {
        const GpuDeviceScope<Runtime> scope(device_);
        Runtime::check(Runtime::stream_synchronize(stream_));
    }

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(DOXYGEN)
    /** @brief Enqueue independent sums using warp-private accumulator storage.
     * @param rows Number of independent sums.
     * @param terms Contributions per sum; zero stores the additive identity.
     * @param task Trivially copyable SumReductionTask with device-callable methods.
     * @note Ordinary captures allocate no storage. Oversized captures use stream-ordered
     * scratch without an explicit synchronization; task.store runs once per row.
     */
    template <SumReductionTask Task>
        requires std::is_trivially_copyable_v<Task>
    void reduce_sum(std::size_t rows, std::size_t terms, Task task) const
    {
        if constexpr (Runtime::static_warp_width != 0)
            reduce_sum_width<Runtime::static_warp_width>(rows, terms, task);
        else
        {
            if (warp_width_ == 32)
                reduce_sum_width<32>(rows, terms, task);
            else
                reduce_sum_width<64>(rows, terms, task);
        }
    }

    /**
     * @brief Enqueue callback(index) for every index below count.
     * @param count Number of invocations; zero submits no work.
     * @param callback Trivially copyable device-callable function object, copied by value.
     * @note Compile the call site as GPU C++20. Launch errors throw immediately;
     * execution errors are reported by synchronize() or a subsequent transfer.
     */
    template <class Callback>
    void for_each(std::size_t count, Callback callback) const
    {
        static_assert(std::is_trivially_copyable_v<Callback>);
        if (count == 0) return;
        const GpuDeviceScope<Runtime> scope(device_);
        constexpr unsigned            threads = 128;
        const auto                    blocks  = block_count(count, threads);
        if constexpr (sizeof(Callback) <= Runtime::inline_callback_limit)
        {
            gpu_for_each<<<blocks, threads, 0, stream_>>>(count, callback);
            Runtime::check(Runtime::last_error());
        }
        else
        {
            for_each_indirect(count, callback, blocks, threads);
        }
    }
#endif

   private:
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(DOXYGEN)
    /// @brief Specialize the reduction for the device's native lane width.
    template <unsigned Width, SumReductionTask Task>
    void reduce_sum_width(std::size_t rows, std::size_t terms, Task task) const
    {
        if (rows == 0) return;
        const GpuDeviceScope<Runtime> scope(device_);
        constexpr unsigned            threads = 128;
        const auto                    blocks  = block_count(rows, threads / Width);
        if constexpr (sizeof(Task) <= Runtime::inline_callback_limit)
        {
            gpu_reduce_sum<Width><<<blocks, threads, 0, stream_>>>(rows, terms, task);
            Runtime::check(Runtime::last_error());
        }
        else
        {
            reduce_sum_indirect<Width>(rows, terms, task, blocks, threads);
        }
    }

    template <class Callback>
    void for_each_indirect(std::size_t     count,
                           const Callback& callback,
                           unsigned        blocks,
                           unsigned        threads) const
    {
        static_assert(std::is_trivially_copyable_v<Callback>);
        Callback* device_callback = nullptr;
        try
        {
            void* allocation = nullptr;
            Runtime::check(Runtime::malloc_async(&allocation, sizeof(Callback), stream_));
            device_callback = static_cast<Callback*>(allocation);
            Runtime::check(Runtime::copy_async(
                device_callback, &callback, sizeof(Callback), Runtime::host_to_device, stream_));
            gpu_for_each_indirect<<<blocks, threads, 0, stream_>>>(count, device_callback);
            Runtime::check(Runtime::last_error());
            Runtime::check(Runtime::free_async(device_callback, stream_));
        }
        catch (...)
        {
            if (device_callback) (void)Runtime::free_async(device_callback, stream_);
            throw;
        }
    }

    template <unsigned Width, SumReductionTask Task>
    void reduce_sum_indirect(std::size_t rows,
                             std::size_t terms,
                             const Task& task,
                             unsigned    blocks,
                             unsigned    threads) const
    {
        static_assert(std::is_trivially_copyable_v<Task>);
        Task* device_task = nullptr;
        try
        {
            void* allocation = nullptr;
            Runtime::check(Runtime::malloc_async(&allocation, sizeof(Task), stream_));
            device_task = static_cast<Task*>(allocation);
            Runtime::check(Runtime::copy_async(
                device_task, &task, sizeof(Task), Runtime::host_to_device, stream_));
            gpu_reduce_sum_indirect<Width>
                <<<blocks, threads, 0, stream_>>>(rows, terms, device_task);
            Runtime::check(Runtime::last_error());
            Runtime::check(Runtime::free_async(device_task, stream_));
        }
        catch (...)
        {
            if (device_task) (void)Runtime::free_async(device_task, stream_);
            throw;
        }
    }
#endif

    // Callers handle zero work before launching. This ceiling division avoids
    // overflow even when count is close to the size_t limit.
    [[nodiscard]] unsigned block_count(std::size_t count,
                                       std::size_t items_per_block) const noexcept
    {
        return static_cast<unsigned>(
            std::min<std::size_t>(1 + (count - 1) / items_per_block, max_grid_blocks_));
    }

    int                           device_;
    typename Runtime::stream_type stream_;
    unsigned                      max_grid_blocks_;
    unsigned                      warp_width_;
};

}  // namespace libewald::execution
