#pragma once

/**
 * @file backends/fftw.hpp
 * @brief FFTW adapter for the libewald host FFT interface.
 */

#ifndef LIBEWALD_HAS_FFTW
#error "The FFTW adapter requires libewald to be built with LIBEWALD_ENABLE_FFTW=ON"
#endif

#include <cstddef>
#include <libewald/ewald/mesh/fft.hpp>
#include <libewald/execution/host.hpp>

namespace libewald::backends
{
/** @brief Adapter from libewald's host FFT interface to FFTW. */
template <std::floating_point Real = double>
class FftwBackend
{
   public:
    static_assert(std::same_as<Real, float> || std::same_as<Real, double>);
    using scalar_type = Real;  ///< Transform precision.
    /**
     * @brief Construct an FFTW backend.
     * @param thread_count Number of worker threads used by new FFTW plans.
     * @param transform Select complex DFTs or native in-place R2C/C2R transforms.
     *
     * FFTW plan execution uses the thread count captured during plan creation.
     * The default is one thread. A backend can be shared by plans with the
     * same configured count; plan construction remains serialized internally.
     */
    explicit FftwBackend(std::size_t  thread_count = 1,
                         FftTransform transform    = FftTransform::complex);

    /// @brief Return the number of threads captured by newly created plans.
    [[nodiscard]] std::size_t thread_count() const noexcept { return thread_count_; }
    /// @brief Return the selected complex or real transform implementation.
    [[nodiscard]] FftTransform transform() const noexcept { return transform_; }

    class Plan;

    /** @brief FFTW-aligned interleaved complex storage. */
    class ComplexBuffer
    {
       public:
        using value_type = Real;  ///< Scalar stored in each complex component.
        /// @brief Construct an empty buffer.
        ComplexBuffer() = default;
        /// @brief Allocate space for the requested number of complex values.
        explicit ComplexBuffer(std::size_t complex_value_count);
        ~ComplexBuffer();

        ComplexBuffer(const ComplexBuffer&)            = delete;
        ComplexBuffer& operator=(const ComplexBuffer&) = delete;
        /// @brief Transfer ownership from another buffer.
        ComplexBuffer(ComplexBuffer&& other) noexcept;
        /// @brief Replace this allocation with another buffer's allocation.
        ComplexBuffer& operator=(ComplexBuffer&& other) noexcept;

        /// @brief Return the number of complex values.
        [[nodiscard]] std::size_t size() const noexcept { return size_; }
        /// @brief Set every real and imaginary component to zero.
        void clear() noexcept;

        /// @brief Borrow the real component at ``index``.
        [[nodiscard]] Real& real(std::size_t index) noexcept;
        /// @brief Borrow the real component at ``index`` as a constant.
        [[nodiscard]] const Real& real(std::size_t index) const noexcept;
        /// @brief Borrow the imaginary component at ``index``.
        [[nodiscard]] Real& imaginary(std::size_t index) noexcept;
        /// @brief Borrow the imaginary component at ``index`` as a constant.
        [[nodiscard]] const Real& imaginary(std::size_t index) const noexcept;

        /// @brief Borrow storage for executor tasks.
        [[nodiscard]] ComplexView<Real> view() noexcept { return {data_, size_}; }
        /// @brief Borrow read-only storage for executor tasks.
        [[nodiscard]] ComplexView<const Real> view() const noexcept { return {data_, size_}; }
        /// @brief FFTW storage is accessible to every host executor.
        template <HostExecutionPolicy Executor>
        void validate(const Executor&) const noexcept
        {
        }

       private:
        friend class Plan;

        Real*       data_ = nullptr;
        std::size_t size_ = 0;
    };

    /** @brief Reusable batched 3D FFTW plan with native in-place storage. */
    class Plan
    {
       public:
        /// @brief Construct an in-place batched 3D transform plan.
        Plan(GridShape    shape,
             std::size_t  batch_size,
             FftDirection direction,
             std::size_t  thread_count = 1,
             FftTransform transform    = FftTransform::complex);
        ~Plan();

        Plan(const Plan&)            = delete;
        Plan& operator=(const Plan&) = delete;
        /// @brief Transfer ownership from another FFTW plan.
        Plan(Plan&& other) noexcept;
        /// @brief Replace this plan with another FFTW plan.
        Plan& operator=(Plan&& other) noexcept;

        /// @brief Return the three-dimensional grid shape.
        [[nodiscard]] GridShape shape() const noexcept { return shape_; }
        /// @brief Return the number of component grids transformed together.
        [[nodiscard]] std::size_t batch_size() const noexcept { return batch_size_; }
        /// @brief Return the required number of complex buffer values.
        [[nodiscard]] std::size_t required_buffer_size() const noexcept
        {
            return spectral_grid(shape_, transform_).point_count() * batch_size_;
        }

        /**
         * @brief Execute the transform in place.
         * @throws std::invalid_argument If the buffer size does not match the plan.
         */
        template <HostExecutionPolicy Executor>
        void execute(ComplexBuffer& buffer, std::span<std::byte>, const Executor&) const
        {
            if (buffer.size() != required_buffer_size())
                throw std::invalid_argument("FFT buffer size does not match the plan");
            if (transform_ == FftTransform::real)
                execute_real_impl(buffer.data_);
            else
                execute_impl(buffer);
        }
        /// @brief FFTW requires no caller-owned work area.
        [[nodiscard]] std::size_t workspace_size() const noexcept { return 0; }
        /// @brief Storage convention used by this plan.
        [[nodiscard]] FftTransform transform() const noexcept { return transform_; }
        /// @brief FFTW plans are usable with either host executor.
        template <HostExecutionPolicy Executor>
        void validate(const Executor&) const noexcept
        {
        }

       private:
        void         execute_impl(ComplexBuffer& buffer) const;
        void         execute_real_impl(Real* data) const;
        GridShape    shape_{};
        std::size_t  batch_size_   = 0;
        std::size_t  point_count_  = 0;
        std::size_t  thread_count_ = 1;
        void*        plan_         = nullptr;
        FftTransform transform_    = FftTransform::complex;
        FftDirection direction_    = FftDirection::forward;
    };

    using buffer_type = ComplexBuffer;  ///< Host-accessible complex storage type.
    using plan_type   = Plan;           ///< Reusable transform plan type.

    /// @brief Allocate a complex buffer compatible with this backend.
    template <HostExecutionPolicy Executor>
    [[nodiscard]] buffer_type make_buffer(std::size_t complex_value_count, const Executor&) const
    {
        return buffer_type(complex_value_count);
    }
    /// @brief Create a reusable in-place batched transform plan.
    template <HostExecutionPolicy Executor>
    [[nodiscard]] plan_type make_plan(GridShape    shape,
                                      std::size_t  batch_size,
                                      FftDirection direction,
                                      const Executor&) const
    {
        return plan_type(shape, batch_size, direction, thread_count_, transform_);
    }

   private:
    std::size_t  thread_count_ = 1;
    FftTransform transform_    = FftTransform::complex;
};

static_assert(FftBackendFor<FftwBackend<>, OpenMPExecutor>);
static_assert(FftBackendFor<FftwBackend<float>, SerialExecutor>);

}  // namespace libewald::backends
// Preserve the established application-facing names.
namespace libewald
{
using backends::FftwBackend;
}  // namespace libewald
