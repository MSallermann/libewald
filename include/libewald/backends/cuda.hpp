#pragma once

/** @file backends/cuda.hpp
 * @brief Explicit CUDA storage, transfers, and asynchronous indexed execution.
 */

#include <cuda_runtime.h>
#if defined(__CUDACC__)
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#endif
#include <algorithm>
#include <cstddef>
#include <libewald/detail/execution_storage.hpp>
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

/**
 * @brief Portable pinned host storage for asynchronous CUDA transfers.
 * @tparam T Trivially copyable and trivially destructible element type.
 *
 * Elements are value-initialized. Keep this storage alive and do not read a
 * download destination or change an upload source until its executor completes.
 * External cudaHostAlloc/cudaHostRegister storage can also be passed as spans.
 */
template <class T>
class CudaHostBuffer
{
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
    static_assert(!std::is_const_v<T> && !std::is_volatile_v<T>);
    static_assert(alignof(T) <= 256);

   public:
    /// @brief Stored element type.
    using value_type = T;
    /// @brief Allocate portable pinned host memory and value-initialize count elements.
    explicit CudaHostBuffer(std::size_t count = 0) : size_(count)
    {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("CUDA host buffer byte count exceeds size_t");
        if (count == 0) return;
        void* allocation = nullptr;
        detail::check_cuda(cudaHostAlloc(&allocation, count * sizeof(T), cudaHostAllocPortable));
        data_ = static_cast<T*>(allocation);
        try
        {
            std::uninitialized_value_construct_n(data_, count);
        }
        catch (...)
        {
            cudaFreeHost(data_);
            throw;
        }
    }
    /// @brief Release pinned storage after queued transfers have completed.
    ~CudaHostBuffer()
    {
        if (data_) cudaFreeHost(data_);
    }
    CudaHostBuffer(const CudaHostBuffer&)            = delete;
    CudaHostBuffer& operator=(const CudaHostBuffer&) = delete;
    /// @brief Transfer ownership without moving elements.
    CudaHostBuffer(CudaHostBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0))
    {
    }
    /// @brief Release current storage and take ownership; finish queued uses first.
    CudaHostBuffer& operator=(CudaHostBuffer&& other) noexcept
    {
        if (this != &other)
        {
            if (data_) cudaFreeHost(data_);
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

namespace detail
{
template <class T>
struct InitializeDeviceElements
{
    T*                        data;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t index) const { data[index] = T{}; }
};
}  // namespace detail

/**
 * @brief Move-only, value-initialized allocation on an explicitly selected device.
 * @tparam T Trivially copyable/destructible type with a device-callable T{}.
 *
 * Allocation is a synchronous preparation step; all elements have their T{}
 * value when construction returns, matching CPU buffers. Transfers enqueue
 * work without waiting and require pinned host spans. Finish queued uses before
 * destruction or move assignment. Cleanup selects the allocation's device.
 */
template <class T>
class CudaBuffer
{
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
    static_assert(!std::is_const_v<T> && !std::is_volatile_v<T>);
    static_assert(alignof(T) <= 256, "CUDA allocation guarantees at least 256-byte alignment");

   public:
    /// @brief Stored element type.
    using value_type = T;
    /// @brief Empty, unbound allocation, suitable for deferred preparation.
    CudaBuffer() = default;
#if defined(__CUDACC__) || defined(DOXYGEN)
    /// @brief Allocate and value-initialize count elements on executor.device(), then wait.
    CudaBuffer(std::size_t count, const CudaExecutor& executor)
        : size_(count), device_(executor.device())
    {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("CUDA buffer byte count exceeds size_t");
        if (count == 0) return;
        const detail::CudaDeviceScope scope(device_);
        void*                         allocation = nullptr;
        detail::check_cuda(cudaMalloc(&allocation, count * sizeof(T)));
        data_ = static_cast<T*>(allocation);
        try
        {
            executor.for_each(count, detail::InitializeDeviceElements<T>{data_});
            executor.synchronize();
        }
        catch (...)
        {
            detail::free_cuda_allocation(data_, device_);
            throw;
        }
    }
#endif
    /// @brief Free storage on its owning device after queued uses have completed.
    ~CudaBuffer() { detail::free_cuda_allocation(data_, device_); }
    CudaBuffer(const CudaBuffer&)            = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;
    /// @brief Transfer ownership and device identity without moving elements.
    CudaBuffer(CudaBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)),
          device_(std::exchange(other.device_, -1))
    {
    }
    /// @brief Release current storage and take ownership; finish queued uses first.
    CudaBuffer& operator=(CudaBuffer&& other) noexcept
    {
        if (this != &other)
        {
            detail::free_cuda_allocation(data_, device_);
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
    void upload_async(std::span<const T> host, const CudaExecutor& executor)
    {
        check_transfer(host.size(), executor);
        if (size_ == 0) return;
        const detail::CudaDeviceScope scope(device_);
        detail::require_pinned_host_memory(host.data());
        detail::check_cuda(cudaMemcpyAsync(
            data_, host.data(), size_ * sizeof(T), cudaMemcpyHostToDevice, executor.stream()));
    }
    /** @brief Enqueue a device-to-pinned-host copy; does not wait.
     * @param host Pinned destination span of size(). Read only after synchronization.
     * @param executor Execution context on the allocation's device.
     */
    void download_async(std::span<T> host, const CudaExecutor& executor) const
    {
        check_transfer(host.size(), executor);
        if (size_ == 0) return;
        const detail::CudaDeviceScope scope(device_);
        detail::require_pinned_host_memory(host.data());
        detail::check_cuda(cudaMemcpyAsync(
            host.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost, executor.stream()));
    }

   private:
    void check_transfer(std::size_t count, const CudaExecutor& executor) const
    {
        if (count != size_) throw std::invalid_argument("CUDA transfer size must match allocation");
        if (device_ != -1 && device_ != executor.device())
            throw std::invalid_argument("CUDA buffer and executor devices differ");
    }
    T*          data_   = nullptr;
    std::size_t size_   = 0;
    int         device_ = -1;
};
#if defined(__CUDACC__)
namespace detail
{
// CUDA supplies only storage, loop dispatch and collectives. The real-space
// evaluator and Verlet searches themselves are the same templates as on CPU.
template <>
struct ExecutionStorage<CudaExecutor>
{
    template <class T>
    using Buffer = CudaBuffer<T>;
    template <class T>
    using HostBuffer = CudaHostBuffer<T>;
    template <class T>
    using Capture = T;

    template <class T>
    static Buffer<T> allocate(std::size_t count, const CudaExecutor& executor)
    {
        return Buffer<T>(count, executor);
    }

    template <class T>
    static void validate(const Buffer<T>& buffer, const CudaExecutor& executor)
    {
        if (buffer.device() != -1 && buffer.device() != executor.device())
            throw std::invalid_argument("CUDA storage and executor devices differ");
    }

    // Preparation owns temporary staging memory, so it must finish the transfer
    // before releasing it. Steady-state caller transfers use the async API.
    template <class T>
    static Buffer<T> upload(const std::vector<T>& values, const CudaExecutor& executor)
    {
        Buffer<T>         result(values.size(), executor);
        CudaHostBuffer<T> staging(values.size());
        std::copy(values.begin(), values.end(), staging.data());
        result.upload_async({staging.data(), staging.size()}, executor);
        executor.synchronize();
        return result;
    }

    static void synchronize(const CudaExecutor& executor) { executor.synchronize(); }

    template <class Task>
    static void for_each(std::size_t count, Task task, const CudaExecutor& executor)
    {
        executor.for_each(count, task);
    }

    template <class Task, class View>
    static void scatter(std::size_t count, Task task, View output, const CudaExecutor& executor)
    {
        executor.for_each(output.size(), ClearMesh<View>{output});
        executor.for_each(count, ScatterMesh<Task, View, AtomicAddMeshValue>{task, output, {}});
    }

    static std::size_t scan(const Buffer<std::size_t>& counts,
                            Buffer<std::size_t>&       offsets,
                            const CudaExecutor&        executor)
    {
        const CudaDeviceScope scope(executor.device());
        // Inclusive counts land at offsets[1..N], with the initial offset zero.
        check_cuda(cudaMemsetAsync(offsets.data(), 0, sizeof(std::size_t), executor.stream()));
        if (counts.size() != 0)
        {
            std::size_t bytes = 0;
            check_cuda(cub::DeviceScan::InclusiveSum(nullptr,
                                                     bytes,
                                                     counts.data(),
                                                     offsets.data() + 1,
                                                     static_cast<int>(counts.size()),
                                                     executor.stream()));
            Buffer<std::byte> scratch(bytes, executor);
            check_cuda(cub::DeviceScan::InclusiveSum(scratch.data(),
                                                     bytes,
                                                     counts.data(),
                                                     offsets.data() + 1,
                                                     static_cast<int>(counts.size()),
                                                     executor.stream()));
            executor.synchronize();
        }
        std::size_t total = 0;
        // Only this scalar crosses to the host, to size the CSR allocation.
        check_cuda(cudaMemcpyAsync(&total,
                                   offsets.data() + counts.size(),
                                   sizeof(total),
                                   cudaMemcpyDeviceToHost,
                                   executor.stream()));
        executor.synchronize();
        return total;
    }

    struct MovementCheck
    {
        Buffer<unsigned>  flags;
        Buffer<unsigned>  result;
        Buffer<std::byte> scratch;
        MovementCheck(std::size_t count, const CudaExecutor& executor)
            : flags(count, executor), result(count == 0 ? 0 : 1, executor)
        {
            if (count != 0)
            {
                const CudaDeviceScope scope(executor.device());
                std::size_t           bytes = 0;
                check_cuda(cub::DeviceReduce::Max(nullptr,
                                                  bytes,
                                                  flags.data(),
                                                  result.data(),
                                                  static_cast<int>(count),
                                                  executor.stream()));
                scratch = Buffer<std::byte>(bytes, executor);
            }
        }
    };

    static bool any_flag(MovementCheck& check, const CudaExecutor& executor)
    {
        if (check.flags.size() == 0) return false;
        const CudaDeviceScope scope(executor.device());
        auto                  bytes = check.scratch.size();
        check_cuda(cub::DeviceReduce::Max(check.scratch.data(),
                                          bytes,
                                          check.flags.data(),
                                          check.result.data(),
                                          static_cast<int>(check.flags.size()),
                                          executor.stream()));
        unsigned result = 0;
        // A host boolean is explicitly synchronous; only this scalar is copied.
        check_cuda(cudaMemcpyAsync(&result,
                                   check.result.data(),
                                   sizeof(result),
                                   cudaMemcpyDeviceToHost,
                                   executor.stream()));
        executor.synchronize();
        return result != 0;
    }
};
}  // namespace detail
#endif
}  // namespace libewald
