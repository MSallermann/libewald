#pragma once

/**
 * @file fft.hpp
 * @brief Backend-independent interfaces for three-dimensional complex FFTs.
 */

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace libewald
{
/** @brief Number of mesh points along each fractional cell axis. */
struct GridShape
{
    std::size_t x;  ///< Points along the first lattice vector.
    std::size_t y;  ///< Points along the second lattice vector.
    std::size_t z;  ///< Points along the third lattice vector.

    /**
     * @brief Return the total number of grid points.
     * @throws std::invalid_argument If an extent is zero.
     * @throws std::length_error If the product cannot be represented by ``size_t``.
     */
    [[nodiscard]] std::size_t point_count() const
    {
        if (x == 0 || y == 0 || z == 0)
        {
            throw std::invalid_argument("FFT grid extents must be positive");
        }
        if (x > std::numeric_limits<std::size_t>::max() / y ||
            x * y > std::numeric_limits<std::size_t>::max() / z)
        {
            throw std::length_error("FFT grid size exceeds size_t");
        }
        return x * y * z;
    }

    /// @brief Compare all three grid extents.
    [[nodiscard]] bool operator==(const GridShape&) const noexcept = default;
};

/** @brief Direction of an unnormalized complex FFT. */
enum class FftDirection : std::uint8_t
{
    forward,   ///< Negative exponential sign.
    backward,  ///< Positive exponential sign.
};

/**
 * @brief Host-accessible split view of backend-owned complex storage.
 *
 * This is the storage contract used by the current CPU particle-mesh
 * algorithm. Device backends may use a different execution path rather than
 * exposing device memory through this concept.
 */
// clang-format currently renders requires-expressions with one token per line.
// Keep these contracts readable until the formatter handles them correctly.
// clang-format off
template <class Buffer>
concept HostComplexBuffer =
    std::movable<Buffer> &&
    requires(Buffer& buffer, const Buffer& const_buffer, std::size_t index) {
        { const_buffer.size() } -> std::same_as<std::size_t>;
        { buffer.clear() } -> std::same_as<void>;
        { buffer.real(index) } -> std::same_as<double&>;
        { const_buffer.real(index) } -> std::same_as<const double&>;
        { buffer.imaginary(index) } -> std::same_as<double&>;
        { const_buffer.imaginary(index) } -> std::same_as<const double&>;
    };

/** @brief Reusable transform plan accepted by the host particle-mesh path. */
template <class Plan, class Buffer>
concept HostFftPlan =
    HostComplexBuffer<Buffer> && std::movable<Plan> &&
    requires(const Plan& plan, Buffer& buffer) {
        { plan.shape() } -> std::same_as<GridShape>;
        { plan.batch_size() } -> std::same_as<std::size_t>;
        { plan.required_buffer_size() } -> std::same_as<std::size_t>;
        { plan.execute(buffer) } -> std::same_as<void>;
    };

/**
 * @brief Adapter contract for a host complex-FFT implementation.
 *
 * A backend creates its own aligned storage and reusable transform plans. The
 * particle-mesh code does not include or call a vendor FFT API directly.
 */
template <class Backend>
concept HostFftBackend =
    std::movable<Backend> && requires {
        typename Backend::buffer_type;
        typename Backend::plan_type;
    } && HostComplexBuffer<typename Backend::buffer_type> &&
    HostFftPlan<typename Backend::plan_type, typename Backend::buffer_type> &&
    requires(const Backend& backend,
             GridShape shape,
             std::size_t value_count,
             std::size_t batch_size,
             FftDirection direction) {
        { backend.make_buffer(value_count) } -> std::same_as<typename Backend::buffer_type>;
        { backend.make_plan(shape, batch_size, direction) }
            -> std::same_as<typename Backend::plan_type>;
    };
// clang-format on

}  // namespace libewald
