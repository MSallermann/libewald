#pragma once

/** @file ewald/mesh/fft.hpp
 * @brief Backend-independent complex views and reusable three-dimensional FFTs.
 */
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <libewald/core/device.hpp>
#include <libewald/ewald/mesh/grid.hpp>
#include <libewald/execution/concepts.hpp>
#include <span>
#include <type_traits>

namespace libewald
{
/** @brief Direction of an unnormalized complex FFT. */
enum class FftDirection : std::uint8_t
{
    forward,   ///< Negative exponential sign.
    backward,  ///< Positive exponential sign.
};

/** @brief Borrowed interleaved complex storage in the executor's memory space.
 * @tparam Real Scalar, optionally const. Views do not own storage or transfer data.
 * Each component grid occupies consecutive complex values; real/imaginary
 * components are accessed without depending on a vendor complex type.
 */
template <class Real>
class ComplexView
{
   public:
    using value_type = std::remove_const_t<Real>;  ///< Scalar precision.

    /// @brief Borrow count complex values; data contains 2 * count scalars.
    LIBEWALD_HOST_DEVICE ComplexView(Real* data, std::size_t count) : data_(data), count_(count) {}
    /// @brief Return the number of complex values.
    [[nodiscard]] LIBEWALD_HOST_DEVICE std::size_t size() const noexcept { return count_; }
    /// @brief Return the underlying pointer without transferring data.
    [[nodiscard]] LIBEWALD_HOST_DEVICE Real* data() const noexcept { return data_; }
    /// @brief Borrow a real component in executor-accessible memory.
    [[nodiscard]] LIBEWALD_HOST_DEVICE Real& real(std::size_t i) const noexcept
    {
        return data_[2 * i];
    }
    /// @brief Borrow an imaginary component in executor-accessible memory.
    [[nodiscard]] LIBEWALD_HOST_DEVICE Real& imaginary(std::size_t i) const noexcept
    {
        return data_[2 * i + 1];
    }
    /// @brief Borrow a consecutive group of component grids.
    [[nodiscard]] LIBEWALD_HOST_DEVICE ComplexView subview(std::size_t offset,
                                                           std::size_t count) const noexcept
    {
        return {data_ + 2 * offset, count};
    }

   private:
    Real*       data_;
    std::size_t count_;
};

// clang-format off
/** @brief Owning FFT buffer exposing a small, copyable execution view. */
template <class Buffer>
concept ComplexBuffer = std::movable<Buffer> &&
    std::floating_point<typename Buffer::value_type> &&
    requires(Buffer& buffer, const Buffer& constant) {
        { constant.size() } -> std::same_as<std::size_t>;
        { buffer.view() } -> std::same_as<ComplexView<typename Buffer::value_type>>;
        { constant.view() } -> std::same_as<ComplexView<const typename Buffer::value_type>>;
    };

/** @brief Structural FFT adapter contract; execution compatibility is checked separately. */
template <class Backend>
concept FftBackend = std::movable<Backend> && requires {
    typename Backend::buffer_type;
    typename Backend::plan_type;
} && ComplexBuffer<typename Backend::buffer_type> && std::movable<typename Backend::plan_type>;

/** @brief FFT adapter usable by an explicit executor.
 * Scratch bytes belong to the caller; zero bytes are permitted. Plans report
 * their requirement before evaluation. Both directions are unnormalized.
 */
template <class Backend, class Executor>
concept FftBackendFor = FftBackend<Backend> && ExecutionPolicy<Executor> &&
    requires(const Backend& backend, const Executor& executor,
             typename Backend::buffer_type& buffer, const typename Backend::plan_type& plan,
             GridShape shape, std::size_t count, FftDirection direction, std::span<std::byte> scratch) {
        { backend.make_buffer(count, executor) } -> std::same_as<typename Backend::buffer_type>;
        { backend.make_plan(shape, count, direction, executor) } -> std::same_as<typename Backend::plan_type>;
        { plan.shape() } -> std::same_as<GridShape>;
        { plan.batch_size() } -> std::same_as<std::size_t>;
        { plan.required_buffer_size() } -> std::same_as<std::size_t>;
        { plan.workspace_size() } -> std::same_as<std::size_t>;
        { plan.validate(executor) } -> std::same_as<void>;
        { buffer.validate(executor) } -> std::same_as<void>;
        { plan.execute(buffer, scratch, executor) } -> std::same_as<void>;
    };
// clang-format on
}  // namespace libewald
