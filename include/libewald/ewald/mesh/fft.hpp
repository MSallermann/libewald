#pragma once

/** @file ewald/mesh/fft.hpp
 * @brief Backend-independent spatial/spectral views and reusable three-dimensional FFTs.
 */
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <libewald/core/device.hpp>
#include <libewald/ewald/mesh/grid.hpp>
#include <libewald/execution/concepts.hpp>
#include <span>
#include <type_traits>

namespace libewald::mesh
{
/** @brief Direction of an unnormalized FFT. */
enum class FftDirection : std::uint8_t
{
    forward,   ///< Negative exponential sign.
    backward,  ///< Positive exponential sign.
};

/** @brief In-place transform storage convention.
 * real uses padded real rows of 2*(z/2+1) scalars and a contiguous
 * x*y*(z/2+1) complex half-spectrum per component. C2R requires Hermitian
 * coefficients, including the boundary planes. Both directions are unnormalized.
 */
enum class FftTransform : std::uint8_t
{
    complex,
    real,
};

/// @brief Stored spectral dimensions; the physical grid remains unchanged.
[[nodiscard]] inline GridShape spectral_grid(GridShape grid, FftTransform transform)
{
    if (transform == FftTransform::real) grid.z = grid.z / 2 + 1;
    return grid;
}

/** @brief Real spatial values in a padded real or interleaved complex allocation.
 * Logical indices exclude padding and are component-major. No data is copied.
 */
template <class Real>
class SpatialView
{
   public:
    using value_type = std::remove_const_t<Real>;
    SpatialView(Real* data, GridShape grid, std::size_t components, FftTransform transform)
        : data_(data),
          count_(grid.point_count() * components),
          z_(grid.z),
          pitch_(transform == FftTransform::real ? 2 * (grid.z / 2 + 1) : 2 * grid.z),
          stride_(transform == FftTransform::real ? 1 : 2)
    {
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE std::size_t size() const noexcept { return count_; }
    /// @brief Borrow the underlying FFT allocation.
    [[nodiscard]] LIBEWALD_HOST_DEVICE Real* data() const noexcept { return data_; }
    /// @brief Borrow a physical z row, including its native FFT padding.
    [[nodiscard]] LIBEWALD_HOST_DEVICE Real* row_data(std::size_t row) const noexcept
    {
        return data_ + row * pitch_;
    }
    /// @brief Scalar stride between adjacent spatial values within one z row.
    [[nodiscard]] LIBEWALD_HOST_DEVICE std::size_t value_stride() const noexcept { return stride_; }
    [[nodiscard]] LIBEWALD_HOST_DEVICE Real&       real(std::size_t i) const noexcept
    {
        if (stride_ == 2) return data_[2 * i];
        return data_[(i / z_) * pitch_ + (i % z_)];
    }
    LIBEWALD_HOST_DEVICE void clear(std::size_t i) const noexcept
    {
        real(i) = 0;
        if (stride_ == 2) data_[2 * i + 1] = 0;
    }

   private:
    Real*       data_;
    std::size_t count_, z_, pitch_, stride_;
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
 * Native real plans expose transform() returning FftTransform::real; legacy
 * plans without this accessor retain the full-complex storage convention.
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
}  // namespace libewald::mesh
// Preserve the established application-facing names.
namespace libewald
{
using mesh::ComplexBuffer;
using mesh::ComplexView;
using mesh::FftBackend;
using mesh::FftBackendFor;
using mesh::FftDirection;
using mesh::FftTransform;
using mesh::SpatialView;
using mesh::spectral_grid;
}  // namespace libewald
