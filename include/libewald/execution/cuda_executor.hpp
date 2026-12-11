#pragma once

/** @file execution/cuda_executor.hpp
 * @brief CUDA stream execution policy and kernel-launch support.
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <libewald/execution/concepts.hpp>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace libewald
{
namespace detail
{
/// @brief Report CUDA failures at the operation that detects them.
inline void check_cuda(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
}

/** @brief Select a device for one operation, restoring the caller's device on exit. */
class CudaDeviceScope
{
   public:
    explicit CudaDeviceScope(int device)
    {
        check_cuda(cudaGetDevice(&previous_));
        changed_ = previous_ != device;
        if (changed_) check_cuda(cudaSetDevice(device));
    }
    ~CudaDeviceScope()
    {
        if (changed_) cudaSetDevice(previous_);
    }
    CudaDeviceScope(const CudaDeviceScope&)            = delete;
    CudaDeviceScope& operator=(const CudaDeviceScope&) = delete;

   private:
    int  previous_ = 0;
    bool changed_  = false;
};

// Destruction cannot report errors. Explicit synchronization reports execution
// failures before release; each allocation remembers its own device for cleanup.
inline void free_cuda_allocation(void* pointer, int device) noexcept
{
    if (!pointer) return;
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess) return;
    if (previous != device && cudaSetDevice(device) != cudaSuccess) return;
    cudaFree(pointer);
    if (previous != device) cudaSetDevice(previous);
}

inline void require_pinned_host_memory(const void* pointer)
{
    cudaPointerAttributes attributes{};
    const auto            status = cudaPointerGetAttributes(&attributes, pointer);
    if (status == cudaErrorInvalidValue)
        cudaGetLastError();
    else
        check_cuda(status);
    if (status == cudaErrorInvalidValue || attributes.type != cudaMemoryTypeHost)
        throw std::invalid_argument("Asynchronous CUDA transfers require pinned host memory");
}

#ifdef __CUDACC__
// CUDA limits the total formal parameter area of a global function to 32764
// bytes.  Leave a small alignment margin for the scalar launch arguments when
// deciding whether a callback can be passed inline.
inline constexpr std::size_t cuda_kernel_parameter_limit = 32764;
inline constexpr std::size_t cuda_inline_callback_limit  = 32704;

template <class Callback>
__global__ void cuda_for_each(std::size_t count, Callback callback)
{
    const std::size_t step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += step)
        callback(index);
}

template <class Callback>
__global__ void cuda_for_each_indirect(std::size_t count, const Callback* callback)
{
    const std::size_t step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += step)
        (*callback)(index);
}

template <SumReductionTask Task>
__global__ void cuda_reduce_sum(std::size_t rows, std::size_t terms, Task task)
{
    using Value                 = typename Task::value_type;
    constexpr unsigned width    = 32;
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
                value.data()[component] +=
                    __shfl_down_sync(0xffffffff, value.data()[component], offset);
        if (lane == 0) task.store(row, value);
    }
}

template <SumReductionTask Task>
__global__ void cuda_reduce_sum_indirect(std::size_t rows, std::size_t terms, const Task* task)
{
    using Value                 = typename Task::value_type;
    constexpr unsigned width    = 32;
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
                value.data()[component] +=
                    __shfl_down_sync(0xffffffff, value.data()[component], offset);
        if (lane == 0) task->store(row, value);
    }
}
#endif
}  // namespace detail

/**
 * @brief Submit indexed callbacks on an explicit CUDA device and borrowed stream.
 *
 * Implements ExecutionPolicy, with callback(index) and synchronize(). Operations
 * select device() and restore the caller's current device. A borrowed stream must
 * belong to this device and outlive submitted work; nullptr selects that device's
 * default stream. Callbacks and referenced storage must be valid on the device.
 *
 * Construction caches cudaDevAttrMaxGridDimX. Launches use the number of blocks
 * needed to cover the work, capped at that device limit; grid-stride loops cover
 * any remaining work. This is a hardware bound, not an occupancy tuning policy.
 * Ordinary callbacks are passed directly in the kernel launch. Oversized
 * callbacks are copied to stream-ordered device scratch and passed indirectly;
 * this avoids CUDA's 32 KiB kernel-parameter limit without synchronizing.
 */
class CudaExecutor
{
   public:
    /// @brief Select a device explicitly and borrow a stream belonging to it.
    explicit CudaExecutor(int device, cudaStream_t stream = nullptr)
        : device_(device), stream_(stream)
    {
        if (device < 0) throw std::invalid_argument("CUDA device index must be nonnegative");
        const detail::CudaDeviceScope scope(device_);
        unsigned                      flags = 0;
        detail::check_cuda(cudaStreamGetFlags(stream_, &flags));
        int max_grid_blocks = 0;
        detail::check_cuda(
            cudaDeviceGetAttribute(&max_grid_blocks, cudaDevAttrMaxGridDimX, device_));
        max_grid_blocks_ = static_cast<unsigned>(max_grid_blocks);
    }

    /// @brief Return the selected CUDA device ordinal.
    [[nodiscard]] int device() const noexcept { return device_; }

    /// @brief Return the borrowed stream for transfers and external CUDA work.
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }

    /// @brief Wait for queued operations and report asynchronous execution errors.
    void synchronize() const
    {
        const detail::CudaDeviceScope scope(device_);
        detail::check_cuda(cudaStreamSynchronize(stream_));
    }

#if defined(__CUDACC__) || defined(DOXYGEN)
    /** @brief Enqueue independent sums using warp-private accumulator storage.
     * @param rows Number of independent sums.
     * @param terms Contributions per sum; zero stores the additive identity.
     * @param task Trivially copyable SumReductionTask with device-callable methods.
     * @note Performs no allocation or synchronization; task.store runs once per row.
     */
    template <SumReductionTask Task>
        requires std::is_trivially_copyable_v<Task>
    void reduce_sum(std::size_t rows, std::size_t terms, Task task) const
    {
        if (rows == 0) return;
        const detail::CudaDeviceScope scope(device_);
        constexpr unsigned            threads = 128;
        const auto                    blocks  = block_count(rows, threads / 32);
        if constexpr (sizeof(Task) <= detail::cuda_inline_callback_limit)
        {
            detail::cuda_reduce_sum<<<blocks, threads, 0, stream_>>>(rows, terms, task);
            detail::check_cuda(cudaGetLastError());
        }
        else
        {
            reduce_sum_indirect(rows, terms, task, blocks, threads);
        }
    }

    /**
     * @brief Enqueue callback(index) for every index below count.
     * @param count Number of invocations; zero submits no work.
     * @param callback Trivially copyable device-callable function object, copied by value.
     * @note Compile the call site as CUDA C++20. Launch errors throw immediately;
     * execution errors are reported by synchronize() or a subsequent transfer.
     */
    template <class Callback>
    void for_each(std::size_t count, Callback callback) const
    {
        static_assert(std::is_trivially_copyable_v<Callback>);
        if (count == 0) return;
        const detail::CudaDeviceScope scope(device_);
        constexpr unsigned            threads = 128;
        const auto                    blocks  = block_count(count, threads);
        if constexpr (sizeof(Callback) <= detail::cuda_inline_callback_limit)
        {
            detail::cuda_for_each<<<blocks, threads, 0, stream_>>>(count, callback);
            detail::check_cuda(cudaGetLastError());
        }
        else
        {
            for_each_indirect(count, callback, blocks, threads);
        }
    }
#endif

   private:
#if defined(__CUDACC__) || defined(DOXYGEN)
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
            detail::check_cuda(cudaMallocAsync(&allocation, sizeof(Callback), stream_));
            device_callback = static_cast<Callback*>(allocation);
            detail::check_cuda(cudaMemcpyAsync(
                device_callback, &callback, sizeof(Callback), cudaMemcpyHostToDevice, stream_));
            detail::cuda_for_each_indirect<<<blocks, threads, 0, stream_>>>(count, device_callback);
            detail::check_cuda(cudaGetLastError());
            detail::check_cuda(cudaFreeAsync(device_callback, stream_));
        }
        catch (...)
        {
            if (device_callback) cudaFreeAsync(device_callback, stream_);
            throw;
        }
    }

    template <SumReductionTask Task>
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
            detail::check_cuda(cudaMallocAsync(&allocation, sizeof(Task), stream_));
            device_task = static_cast<Task*>(allocation);
            detail::check_cuda(
                cudaMemcpyAsync(device_task, &task, sizeof(Task), cudaMemcpyHostToDevice, stream_));
            detail::cuda_reduce_sum_indirect<<<blocks, threads, 0, stream_>>>(
                rows, terms, device_task);
            detail::check_cuda(cudaGetLastError());
            detail::check_cuda(cudaFreeAsync(device_task, stream_));
        }
        catch (...)
        {
            if (device_task) cudaFreeAsync(device_task, stream_);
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

    int          device_;
    cudaStream_t stream_;
    unsigned     max_grid_blocks_;
};

#if defined(__CUDACC__)
static_assert(ExecutionPolicy<CudaExecutor>);
static_assert(SumExecutionPolicy<CudaExecutor>);
static_assert(!HostExecutionPolicy<CudaExecutor>);
#endif

}  // namespace libewald
