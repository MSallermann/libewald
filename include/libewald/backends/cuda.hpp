#pragma once

/** @file cuda.hpp
 * @brief Explicit CUDA storage, transfers, and asynchronous indexed execution.
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>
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

#ifdef __CUDACC__
template <class Callback>
__global__ void cuda_for_each(std::size_t count, Callback callback)
{
    const std::size_t step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += step)
        callback(index);
}
#endif
}  // namespace detail

/**
 * @brief Submit indexed device callbacks to a borrowed CUDA stream.
 *
 * This is a device executor, not a host ExecutionPolicy: callbacks receive only
 * an index, run asynchronously, and cannot access ordinary host memory. No
 * stable CPU-style worker index or per-worker host workspace is provided.
 * The stream and all referenced storage must outlive queued work. Keep the
 * CUDA device current on the host thread for all operations on this executor.
 */
class CudaExecutor
{
   public:
    /// @brief Borrow a stream; nullptr selects the CUDA default stream.
    explicit CudaExecutor(cudaStream_t stream = nullptr) noexcept : stream_(stream) {}

    /// @brief Return the borrowed stream for transfers and external CUDA work.
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }

    /// @brief Wait for queued operations and report asynchronous execution errors.
    void synchronize() const { detail::check_cuda(cudaStreamSynchronize(stream_)); }

#if defined(__CUDACC__) || defined(DOXYGEN)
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
        constexpr unsigned threads = 128;
        const auto         blocks =
            static_cast<unsigned>(std::min<std::size_t>(1 + (count - 1) / threads, 65535));
        detail::cuda_for_each<<<blocks, threads, 0, stream_>>>(count, callback);
        detail::check_cuda(cudaGetLastError());
    }
#endif

   private:
    cudaStream_t stream_;
};

/**
 * @brief Move-only, uninitialized device allocation with explicit host transfers.
 * @tparam T Trivially copyable and trivially destructible element type.
 *
 * Allocate once, then construct TensorFieldView objects over data() to describe
 * tensor shapes and strides. data() must never be dereferenced on the host.
 * No implicit transfers, resizing, or element initialization take place.
 * Finish queued uses before destruction or move assignment; keep the allocation's
 * CUDA device current. External device allocations can be viewed directly without
 * using this owner.
 */
template <class T>
class CudaBuffer
{
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
    static_assert(!std::is_const_v<T> && !std::is_volatile_v<T>);
    static_assert(alignof(T) <= 256, "CUDA allocation guarantees at least 256-byte alignment");

   public:
    /// Stored element type.
    using value_type = T;

    /// @brief Allocate count elements without initializing them; zero allocates nothing.
    explicit CudaBuffer(std::size_t count = 0) : size_(count)
    {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("CUDA buffer byte count exceeds size_t");
        if (count != 0)
        {
            void* allocation = nullptr;
            detail::check_cuda(cudaMalloc(&allocation, count * sizeof(T)));
            data_ = static_cast<T*>(allocation);
        }
    }

    /// @brief Release storage after the caller has finished all queued uses.
    ~CudaBuffer()
    {
        if (data_) cudaFree(data_);
    }
    CudaBuffer(const CudaBuffer&)            = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    /// @brief Transfer ownership without moving device elements.
    CudaBuffer(CudaBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0))
    {
    }

    /// @brief Release this allocation and take ownership of another.
    CudaBuffer& operator=(CudaBuffer&& other) noexcept
    {
        if (this != &other)
        {
            if (data_) cudaFree(data_);
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    /// @brief Return the device pointer, for views or external device operations.
    [[nodiscard]] T* data() noexcept { return data_; }
    /// @brief Return a read-only device pointer.
    [[nodiscard]] const T* data() const noexcept { return data_; }
    /// @brief Return the allocated element count.
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    /** @brief Copy the entire host span to device storage on executor's stream and wait.
     * @param host Host elements; count must equal size(). Pageable memory is supported.
     * @param executor Stream that orders this transfer and earlier device work.
     */
    void upload(std::span<const T> host, const CudaExecutor& executor)
    {
        check_size(host.size());
        if (size_ != 0)
            detail::check_cuda(cudaMemcpyAsync(
                data_, host.data(), size_ * sizeof(T), cudaMemcpyHostToDevice, executor.stream()));
        executor.synchronize();
    }

    /** @brief Copy all elements to a host span on executor's stream and wait.
     * @param host Destination; count must equal size().
     * @param executor Stream that orders the transfer after the producing calculation.
     */
    void download(std::span<T> host, const CudaExecutor& executor) const
    {
        check_size(host.size());
        if (size_ != 0)
            detail::check_cuda(cudaMemcpyAsync(
                host.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost, executor.stream()));
        executor.synchronize();
    }

   private:
    void check_size(std::size_t count) const
    {
        if (count != size_) throw std::invalid_argument("CUDA transfer size must match allocation");
    }

    T*          data_ = nullptr;
    std::size_t size_ = 0;
};
}  // namespace libewald
