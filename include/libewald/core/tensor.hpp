#pragma once

/** @file core/tensor.hpp
 * @brief Fixed-shape tensor values and non-owning strided views.
 *
 * @par Owning values and borrowed views
 * @code{.cpp}
 * #include <libewald/core/tensor.hpp>
 *
 * libewald::Tensor<double, 3, 3> moment; // All nine components start at zero.
 * moment(0, 1) = 2.0;
 * auto view = moment.view();
 * view(0, 1) = 4.0;                    // Also changes moment(0, 1).
 * libewald::TensorView<const double, 3, 3> read_only = view;
 * double value = read_only(0, 1);       // 4.0; cannot assign through read_only.
 * auto copy = moment;                  // Independent owning copy.
 * @endcode
 *
 * @par External storage and padding
 * Strides are element offsets. Here each logical row has three components,
 * but occupies four doubles in storage. The view does not own or resize it.
 * @code{.cpp}
 * double storage[8]{};
 * libewald::TensorView<double, 2, 3> rows(storage, {4, 1});
 * rows(1, 2) = 7.0;                    // Writes storage[6].
 * libewald::TensorView<double, 3, 2> transposed(storage, {1, 4});
 * double value = transposed(2, 1);      // Reads the same storage[6].
 * @endcode
 *
 * @par Explicit alignment
 * @code{.cpp}
 * libewald::AlignedTensor<double, 32, 3> dipoles[2];
 * dipoles[1](2) = 1.0;                 // Each tensor starts on a 32-byte boundary.
 * auto view = dipoles[1].view();       // View retains the compile-time shape.
 * @endcode
 *
 * Shape is fixed at compile time; view strides are supplied at runtime. Access
 * uses zero-based indices. Keep owners alive while using their views. These
 * types currently provide storage and indexing, not tensor algebra operations.
 */

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <libewald/core/device.hpp>
#include <type_traits>

namespace libewald
{

namespace detail
{
/// @brief Internal compile-time metadata and indexing operations.
template <std::size_t... Extents>
struct TensorIndexing
{
    static_assert(((Extents > 0) && ...), "Tensor extents must be positive");
    static constexpr std::size_t rank = sizeof...(Extents);  ///< Number of axes.
    static constexpr std::size_t size =
        (std::size_t{1} * ... * Extents);  ///< Logical component count.
    static constexpr std::array<std::size_t, rank> extents{Extents...};  ///< Length of each axis.
    /// Signed offsets in elements, allowing views with reversed axes.
    using strides_type = std::array<std::ptrdiff_t, rank>;

    /// @brief Return row-major strides, with the last axis varying fastest.
    LIBEWALD_HOST_DEVICE static constexpr strides_type contiguous_strides() noexcept
    {
        // Local shape storage can be runtime-indexed on both host and device.
        constexpr auto shape = extents;
        strides_type   result{};
        std::ptrdiff_t stride = 1;
        // Walk backwards so each stride is the product of the trailing extents.
        for (std::size_t axis = rank; axis > 0; --axis)
        {
            result[axis - 1] = stride;
            stride *= static_cast<std::ptrdiff_t>(shape[axis - 1]);
        }
        return result;
    }

    /// @brief Map logical coordinates to a signed element offset.
    /// @pre Each index is nonnegative and smaller than its axis extent.
    template <std::integral... Indices>
        requires(sizeof...(Indices) == rank)
    LIBEWALD_HOST_DEVICE static constexpr std::ptrdiff_t offset(const strides_type& strides,
                                                                Indices... indices) noexcept
    {
        constexpr auto                         shape = extents;
        const std::array<std::ptrdiff_t, rank> coordinates{static_cast<std::ptrdiff_t>(indices)...};
        std::ptrdiff_t                         result = 0;
        for (std::size_t axis = 0; axis != rank; ++axis)
        {
            assert(coordinates[axis] >= 0);
            assert(static_cast<std::size_t>(coordinates[axis]) < shape[axis]);
            // Strides need not describe contiguous or even forward-moving storage.
            result += coordinates[axis] * strides[axis];
        }
        return result;
    }
};
}  // namespace detail

/**
 * @brief Non-owning tensor with compile-time extents and runtime element strides.
 * @tparam T Element type; use const T for read-only access.
 * @tparam Extents Positive axis lengths; an empty list represents a scalar.
 *
 * Strides may describe padding, transposition, interleaving, or reversed axes.
 * Copying a view copies its pointer and strides, not its elements. A const view
 * object does not make its elements const, following std::span semantics.
 *
 * @pre The caller keeps all addressed elements alive for the lifetime of the view.
 * @note No alignment beyond the requirements of T is assumed.
 */
template <class T, std::size_t... Extents>
class TensorView
{
    using Indexing = libewald::detail::TensorIndexing<Extents...>;

   public:
    /// Element type with any const qualifier removed.
    using value_type = std::remove_const_t<T>;
    /// Signed offset in elements for each logical axis.
    using strides_type = typename Indexing::strides_type;

    /// Number of logical axes.
    static constexpr std::size_t rank = Indexing::rank;
    /// Number of logical components.
    static constexpr std::size_t size = Indexing::size;
    /// Length of each logical axis.
    static constexpr std::array<std::size_t, rank> extents = Indexing::extents;

    /// @brief View contiguous row-major storage.
    /// @param data Pointer to at least size live elements; must not be null.
    LIBEWALD_HOST_DEVICE explicit constexpr TensorView(T* data) noexcept
        : TensorView(data, Indexing::contiguous_strides())
    {
    }

    /// @brief View storage with an explicit stride for each axis.
    /// @param data Pointer to the logical origin (all indices zero), not necessarily
    /// the beginning of the underlying allocation; must not be null.
    /// @param strides Signed strides measured in elements, not bytes.
    /// @pre Every logical index maps to a valid element in the underlying storage.
    LIBEWALD_HOST_DEVICE constexpr TensorView(T* data, strides_type strides) noexcept
        : data_(data), strides_(strides)
    {
        assert(data != nullptr);
    }

    /**
     * @brief Convert compatible views, allowing mutable-to-const conversion only.
     * @tparam U Element type of the source view.
     * @param other Source view with the same compile-time extents.
     */
    template <class U>
        requires std::is_convertible_v<U (*)[], T (*)[]>
    LIBEWALD_HOST_DEVICE constexpr TensorView(const TensorView<U, Extents...>& other) noexcept
        : data_(other.data()), strides_(other.strides())
    {
    }

    /// @brief Access a component using one index per axis, or no indices for a scalar.
    /// @param indices Zero-based logical component indices.
    /// @pre All indices are in bounds; checked by assertions in debug builds.
    /// @return Reference to the addressed element, preserving T's constness.
    template <std::integral... Indices>
        requires(sizeof...(Indices) == Indexing::rank)
    LIBEWALD_HOST_DEVICE constexpr T& operator()(Indices... indices) const noexcept
    {
        return data_[Indexing::offset(strides_, indices...)];
    }

    /// @brief Return the logical origin; this does not imply contiguous storage.
    /// @return Pointer to the element at logical index zero on every axis.
    LIBEWALD_HOST_DEVICE constexpr T* data() const noexcept { return data_; }
    /// @brief Return the per-axis strides in elements.
    /// @return Reference to the runtime stride array owned by this view.
    LIBEWALD_HOST_DEVICE constexpr const strides_type& strides() const noexcept { return strides_; }

   private:
    T*           data_;
    strides_type strides_;
};

/**
 * @brief Owning row-major tensor with explicit object alignment.
 * @tparam T Unqualified element type. Elements are value-initialized.
 * @tparam Alignment Alignment in bytes: a supported power of two at least alignof(T).
 * @tparam Extents Positive axis lengths; an empty list represents a scalar.
 *
 * Components occupy inline storage and copies own independent values. Arithmetic
 * elements start at zero. Alignment may introduce tail padding between tensor
 * objects, but does not pad individual rows or guarantee their SIMD alignment.
 *
 * @warning Views and pointers must not outlive their owner. Creating them from
 * temporary owners is disabled to prevent immediately dangling references.
 */
template <class T, std::size_t Alignment, std::size_t... Extents>
class alignas(Alignment) AlignedTensor
{
    using Indexing = libewald::detail::TensorIndexing<Extents...>;
    static_assert(!std::is_const_v<T> && !std::is_volatile_v<T>);
    static_assert(Alignment >= alignof(T) && (Alignment & (Alignment - 1)) == 0,
                  "Alignment must be a power of two and at least alignof(T)");

   public:
    /// Stored element type.
    using value_type = T;
    /// Signed offset in elements for each logical axis.
    using strides_type = typename Indexing::strides_type;

    /// Number of logical axes.
    static constexpr std::size_t rank = Indexing::rank;
    /// Number of logical components.
    static constexpr std::size_t size = Indexing::size;
    /// Length of each logical axis.
    static constexpr std::array<std::size_t, rank> extents = Indexing::extents;

    /// @brief Access a mutable component; use no indices for a scalar.
    /// @param indices Zero-based logical component indices.
    /// @pre All indices are in bounds; checked by assertions in debug builds.
    /// @return Mutable reference to the selected component.
    template <std::integral... Indices>
        requires(sizeof...(Indices) == Indexing::rank)
    LIBEWALD_HOST_DEVICE constexpr T& operator()(Indices... indices) noexcept
    {
        return data_[Indexing::offset(Indexing::contiguous_strides(), indices...)];
    }

    /// @brief Access a read-only component; use no indices for a scalar.
    /// @param indices Zero-based logical component indices.
    /// @pre All indices are in bounds; checked by assertions in debug builds.
    /// @return Read-only reference to the selected component.
    template <std::integral... Indices>
        requires(sizeof...(Indices) == Indexing::rank)
    LIBEWALD_HOST_DEVICE constexpr const T& operator()(Indices... indices) const noexcept
    {
        return data_[Indexing::offset(Indexing::contiguous_strides(), indices...)];
    }

    /// @brief Return the start of the size contiguous logical components.
    /// @return Pointer to the first component.
    LIBEWALD_HOST_DEVICE constexpr T* data() & noexcept { return data_.data(); }
    /// @brief Return read-only access to the contiguous logical components.
    /// @return Read-only pointer to the first component.
    LIBEWALD_HOST_DEVICE constexpr const T* data() const& noexcept { return data_.data(); }
    // A temporary would leave the returned pointer dangling at the end of the expression.
    T*       data() &&      = delete;
    const T* data() const&& = delete;

    /// @brief Borrow a mutable view without copying any components.
    /// @return Mutable view with the same compile-time extents.
    LIBEWALD_HOST_DEVICE constexpr TensorView<T, Extents...> view() & noexcept
    {
        return TensorView<T, Extents...>(data());
    }
    /// @brief Borrow a read-only view without copying any components.
    /// @return Read-only view with the same compile-time extents.
    LIBEWALD_HOST_DEVICE constexpr TensorView<const T, Extents...> view() const& noexcept
    {
        return TensorView<const T, Extents...>(data());
    }
    TensorView<T, Extents...>       view() &&      = delete;
    TensorView<const T, Extents...> view() const&& = delete;

    /// @brief Return row-major strides in elements, excluding object tail padding.
    /// @return Compile-time shape strides in row-major order.
    LIBEWALD_HOST_DEVICE static constexpr strides_type strides() noexcept
    {
        return Indexing::contiguous_strides();
    }

   private:
    std::array<T, Indexing::size> data_{};
};

/**
 * @brief Naturally aligned owning tensor.
 * @tparam T Unqualified element type.
 * @tparam Extents Positive axis lengths; an empty list represents a scalar.
 *
 * Use AlignedTensor<double, 32, 3> for a three-component value aligned to 32 bytes.
 * A scalar Tensor<double> has one component, accessed with operator()().
 */
template <class T, std::size_t... Extents>
using Tensor = AlignedTensor<T, alignof(T), Extents...>;

}  // namespace libewald
