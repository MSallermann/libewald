#pragma once

/** @file backends/cufft.hpp
 * @brief cuFFT adapter with explicit streams and caller-owned transform scratch.
 */
#include <cufft.h>

#include <climits>
#include <libewald/ewald/mesh/fft.hpp>
#include <libewald/execution/cuda.hpp>
#include <memory>
#include <mutex>
#include <string>

namespace libewald
{
namespace detail
{
inline void check_cufft(cufftResult result)
{
    if (result != CUFFT_SUCCESS)
        throw std::runtime_error("cuFFT failed with status " +
                                 std::to_string(static_cast<int>(result)));
}
}  // namespace detail

/** @brief Batched complex or real FFT adapter for CudaExecutor.
 * Plans bind the supplied stream and scratch on each execution. No stream is
 * retained by libewald. Preparation may allocate and synchronize; execution
 * enqueues work without allocating. Finish queued uses before destroying plans.
 */
template <std::floating_point Real = double>
class CufftBackend
{
    static_assert(std::same_as<Real, float> || std::same_as<Real, double>);

   public:
    using scalar_type = Real;  ///< Transform precision.
    /// @brief Select complex transforms or native in-place R2C/C2R storage.
    explicit CufftBackend(FftTransform transform = FftTransform::complex) : transform_(transform)
    {
        if (transform != FftTransform::complex && transform != FftTransform::real)
            throw std::invalid_argument("Invalid FFT transform kind");
    }
    /// @brief Return the selected transform implementation.
    [[nodiscard]] FftTransform transform() const noexcept { return transform_; }
    /** @brief Owning device complex buffer with interleaved scalar storage. */
    class ComplexBuffer
    {
       public:
        using value_type = Real;  ///< Precision of each complex component.

        /// @brief Construct an empty, unbound buffer.
        ComplexBuffer() = default;
        /// @brief Allocate count complex values on the executor device and initialize to zero.
        ComplexBuffer(std::size_t count, const CudaExecutor& executor)
            : data_(scalar_count(count), executor)
        {
        }
        /// @brief Number of allocated complex values.
        [[nodiscard]] std::size_t size() const noexcept { return data_.size() / 2; }
        /// @brief Borrow a mutable device view.
        [[nodiscard]] ComplexView<Real> view() noexcept { return {data_.data(), size()}; }
        /// @brief Borrow a read-only device view.
        [[nodiscard]] ComplexView<const Real> view() const noexcept
        {
            return {data_.data(), size()};
        }
        /// @brief Borrow the underlying buffer for explicit pinned-host transfers.
        [[nodiscard]] CudaBuffer<Real>& storage() noexcept { return data_; }
        /// @brief Reject an executor on a different device before submitting work.
        void validate(const CudaExecutor& executor) const
        {
            if (data_.device() != -1 && data_.device() != executor.device())
                throw std::invalid_argument("FFT buffer and executor devices differ");
        }

       private:
        static std::size_t scalar_count(std::size_t count)
        {
            if (count > std::numeric_limits<std::size_t>::max() / 2)
                throw std::length_error("Complex buffer size exceeds size_t");
            return 2 * count;
        }
        CudaBuffer<Real> data_;
    };

    /** @brief Reusable transform handle; scratch belongs to each evaluation workspace. */
    class Plan
    {
        struct State
        {
            cufftHandle handle = 0;
            int         device;
            // Serialize handle reconfiguration and submission, not GPU execution.
            // Distinct concurrent evaluations must provide distinct work areas.
            mutable std::mutex submission;
            explicit State(int device) : device(device) {}
            ~State()
            {
                if (!handle) return;
                int previous = 0;
                if (cudaGetDevice(&previous) != cudaSuccess) return;
                if (previous != device && cudaSetDevice(device) != cudaSuccess) return;
                cufftDestroy(handle);
                if (previous != device) cudaSetDevice(previous);
            }
        };

       public:
        /// @brief Prepare a batched transform without allocating its work area.
        Plan(GridShape           shape,
             std::size_t         batch,
             FftDirection        direction,
             const CudaExecutor& executor,
             FftTransform        transform = FftTransform::complex)
            : shape_(shape),
              batch_(batch),
              points_(shape.point_count()),
              direction_(direction),
              transform_(transform),
              state_(std::make_unique<State>(executor.device()))
        {
            if ((transform != FftTransform::complex && transform != FftTransform::real) ||
                (direction != FftDirection::forward && direction != FftDirection::backward))
                throw std::invalid_argument("Invalid FFT transform kind or direction");
            if (batch == 0) throw std::invalid_argument("FFT batch size must be positive");
            if (shape.x > INT_MAX || shape.y > INT_MAX || shape.z > INT_MAX || points_ > INT_MAX ||
                batch > INT_MAX || points_ > std::numeric_limits<std::size_t>::max() / batch)
                throw std::length_error("FFT dimensions exceed the cuFFT integer interface");
            const detail::CudaDeviceScope scope(executor.device());
            detail::check_cufft(cufftCreate(&state_->handle));
            detail::check_cufft(cufftSetAutoAllocation(state_->handle, 0));
            int dimensions[3]{
                static_cast<int>(shape.x), static_cast<int>(shape.y), static_cast<int>(shape.z)};
            auto       type        = std::same_as<Real, float> ? CUFFT_C2C : CUFFT_Z2Z;
            const auto half_grid   = spectral_grid(shape, FftTransform::real);
            const auto half_points = half_grid.point_count();
            const auto half_z      = half_grid.z;
            int        real_embed[3]{dimensions[0], dimensions[1], dimensions[2]};
            int        complex_embed[3]{dimensions[0], dimensions[1], dimensions[2]};
            int        input_distance  = static_cast<int>(points_);
            int        output_distance = input_distance;
            int*       input_embed     = nullptr;
            int*       output_embed    = nullptr;
            if (transform == FftTransform::real)
            {
                if (half_points > INT_MAX / 2 || half_z > INT_MAX / 2)
                    throw std::length_error(
                        "Padded real FFT dimensions exceed the cuFFT integer interface");
                real_embed[2]      = static_cast<int>(2 * half_z);
                complex_embed[2]   = static_cast<int>(half_z);
                const bool forward = direction == FftDirection::forward;
                type               = forward ? (std::same_as<Real, float> ? CUFFT_R2C : CUFFT_D2Z)
                                             : (std::same_as<Real, float> ? CUFFT_C2R : CUFFT_Z2D);
                input_embed        = forward ? real_embed : complex_embed;
                output_embed       = forward ? complex_embed : real_embed;
                input_distance     = static_cast<int>(half_points * (forward ? 2 : 1));
                output_distance    = static_cast<int>(half_points * (forward ? 1 : 2));
            }
            detail::check_cufft(cufftMakePlanMany(state_->handle,
                                                  3,
                                                  dimensions,
                                                  input_embed,
                                                  1,
                                                  input_distance,
                                                  output_embed,
                                                  1,
                                                  output_distance,
                                                  type,
                                                  static_cast<int>(batch),
                                                  &scratch_bytes_));
        }
        /// @brief Return transform dimensions.
        [[nodiscard]] GridShape shape() const noexcept { return shape_; }
        /// @brief Number of component grids transformed together.
        [[nodiscard]] std::size_t batch_size() const noexcept { return batch_; }
        /// @brief Required number of complex values.
        [[nodiscard]] std::size_t required_buffer_size() const noexcept
        {
            return spectral_grid(shape_, transform_).point_count() * batch_;
        }
        /// @brief Required caller-owned device scratch in bytes.
        [[nodiscard]] std::size_t workspace_size() const noexcept { return scratch_bytes_; }
        /// @brief Storage convention used by this plan.
        [[nodiscard]] FftTransform transform() const noexcept { return transform_; }
        /// @brief Reject an executor on a different device before submitting work.
        void validate(const CudaExecutor& executor) const
        {
            if (!state_ || state_->device != executor.device())
                throw std::invalid_argument(
                    "FFT plan belongs to a different CUDA device or was moved from");
        }
        /** @brief Enqueue a transform with explicit stream and nonoverlapping scratch.
         * The buffer and scratch must stay alive until completion. Scratch is
         * device memory, suitably aligned by CudaBuffer allocation. Concurrent
         * calls may share this plan but must use distinct buffers and scratch.
         */
        void execute(ComplexBuffer&       buffer,
                     std::span<std::byte> scratch,
                     const CudaExecutor&  executor) const
        {
            validate(executor);
            buffer.validate(executor);
            if (buffer.size() != required_buffer_size() || scratch.size() < workspace_size())
                throw std::invalid_argument("FFT buffer or scratch size does not match the plan");
            const detail::CudaDeviceScope scope(executor.device());
            const std::lock_guard         lock(state_->submission);
            detail::check_cufft(cufftSetStream(state_->handle, executor.stream()));
            detail::check_cufft(cufftSetWorkArea(state_->handle, scratch.data()));
            if (transform_ == FftTransform::real)
            {
                auto* data    = buffer.view().data();
                auto* complex = reinterpret_cast<std::conditional_t<std::same_as<Real, float>,
                                                                    cufftComplex,
                                                                    cufftDoubleComplex>*>(data);
                if (direction_ == FftDirection::forward)
                {
                    if constexpr (std::same_as<Real, float>)
                        detail::check_cufft(cufftExecR2C(state_->handle, data, complex));
                    else
                        detail::check_cufft(cufftExecD2Z(state_->handle, data, complex));
                }
                else
                {
                    if constexpr (std::same_as<Real, float>)
                        detail::check_cufft(cufftExecC2R(state_->handle, complex, data));
                    else
                        detail::check_cufft(cufftExecZ2D(state_->handle, complex, data));
                }
                return;
            }
            const int sign = direction_ == FftDirection::forward ? CUFFT_FORWARD : CUFFT_INVERSE;
            if constexpr (std::same_as<Real, float>)
            {
                auto* data = reinterpret_cast<cufftComplex*>(buffer.view().data());
                detail::check_cufft(cufftExecC2C(state_->handle, data, data, sign));
            }
            else
            {
                auto* data = reinterpret_cast<cufftDoubleComplex*>(buffer.view().data());
                detail::check_cufft(cufftExecZ2Z(state_->handle, data, data, sign));
            }
        }

       private:
        GridShape              shape_;
        std::size_t            batch_, points_, scratch_bytes_ = 0;
        FftDirection           direction_;
        FftTransform           transform_;
        std::unique_ptr<State> state_;
    };
    using buffer_type = ComplexBuffer;  ///< Device complex allocation.
    using plan_type   = Plan;           ///< Reusable transform handle.

    /// @brief Prepare zero-initialized complex storage on the supplied executor.
    [[nodiscard]] buffer_type make_buffer(std::size_t count, const CudaExecutor& executor) const
    {
        return buffer_type(count, executor);
    }
    /// @brief Prepare a reusable transform; no stream or work area is bound until execution.
    [[nodiscard]] plan_type make_plan(GridShape           shape,
                                      std::size_t         batch,
                                      FftDirection        direction,
                                      const CudaExecutor& executor) const
    {
        return plan_type(shape, batch, direction, executor, transform_);
    }

   private:
    FftTransform transform_ = FftTransform::complex;
};
#ifdef __CUDACC__
static_assert(FftBackendFor<CufftBackend<>, CudaExecutor>);
static_assert(FftBackendFor<CufftBackend<float>, CudaExecutor>);
#endif
}  // namespace libewald
