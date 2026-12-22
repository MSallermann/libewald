#pragma once

/**
 * @file core/tensor_field.hpp
 * @brief Runtime-sized collections of fixed-shape tensor values.
 */

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <libewald/core/tensor.hpp>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace libewald
{

/**
 * @brief Non-owning runtime-sized field of fixed-shape tensors.
 * @tparam T Element type; use const T for read-only access.
 * @tparam Extents Compile-time shape of each tensor in the field.
 *
 * The logical shape is ``(field_size, Extents...)``. All strides are runtime
 * element offsets. The first stride moves between tensors; the remaining
 * strides move along the tensor axes. This permits array-of-structures,
 * structure-of-arrays, padded, interleaved, and sliced layouts.
 *
 * Copying a field view copies its pointer, size, and strides. It never copies
 * elements. A const view object does not make its elements const; use
 * ``TensorFieldView<const T, ...>`` for read-only access.
 *
 * @pre The caller keeps every addressed element alive for the lifetime of the
 * view.
 */
template <class T, std::size_t... Extents>
class TensorFieldView
{
    using Indexing = libewald::detail::TensorIndexing<Extents...>;

   public:
    /// Element type with any const qualifier removed.
    using value_type = std::remove_const_t<T>;
    /// Signed element strides for the field axis followed by the tensor axes.
    using strides_type = std::array<std::ptrdiff_t, Indexing::rank + 1>;
    /// View type returned for one tensor in the field.
    using tensor_view_type = TensorView<T, Extents...>;

    /// Number of axes in each tensor, excluding the runtime field axis.
    static constexpr std::size_t rank = Indexing::rank;
    /// Number of logical components in each tensor.
    static constexpr std::size_t tensor_size = Indexing::size;
    /// Compile-time shape of each tensor.
    static constexpr std::array<std::size_t, rank> extents = Indexing::extents;

    /**
     * @brief View a contiguous row-major field.
     * @param data Pointer to at least ``field_size * tensor_size`` live elements.
     * @param field_size Number of tensors in the field.
     */
    LIBEWALD_HOST_DEVICE constexpr TensorFieldView(T* data, std::size_t field_size) noexcept
        : TensorFieldView(data, field_size, contiguous_strides())
    {
    }

    /**
     * @brief View an external field with explicit element strides.
     * @param data Pointer to the logical origin; it may be null only for an empty field.
     * @param field_size Number of tensors in the field.
     * @param strides Field-axis stride followed by one stride per tensor axis.
     * @pre Every logical index maps to a live element in the underlying storage.
     */
    LIBEWALD_HOST_DEVICE constexpr TensorFieldView(T*           data,
                                                   std::size_t  field_size,
                                                   strides_type strides) noexcept
        : data_(data), field_size_(field_size), strides_(strides)
    {
        assert(data != nullptr || field_size == 0);
        assert(field_size <= static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()));
    }

    /**
     * @brief Convert compatible views, allowing mutable-to-const conversion only.
     * @tparam U Element type of the source field view.
     * @param other Source view with the same per-tensor shape.
     */
    template <class U>
        requires std::is_convertible_v<U (*)[], T (*)[]>
    LIBEWALD_HOST_DEVICE constexpr TensorFieldView(
        const TensorFieldView<U, Extents...>& other) noexcept
        : data_(other.data()), field_size_(other.size()), strides_(other.strides())
    {
    }

    /**
     * @brief Access a component using a field index followed by tensor indices.
     * @param field_index Zero-based tensor index in the field.
     * @param indices Zero-based component indices within that tensor.
     * @return Reference to the addressed element, preserving T's constness.
     */
    template <std::integral... Indices>
        requires(sizeof...(Indices) == rank)
    LIBEWALD_HOST_DEVICE constexpr T& operator()(std::size_t field_index,
                                                 Indices... indices) const noexcept
    {
        return (*this)[field_index](indices...);
    }

    /**
     * @brief Borrow one tensor from the field.
     * @param field_index Zero-based tensor index in the field.
     * @return Tensor view retaining the field's component strides.
     */
    LIBEWALD_HOST_DEVICE constexpr tensor_view_type operator[](
        std::size_t field_index) const noexcept
    {
        assert(field_index < field_size_);
        return tensor_view_type(data_ + static_cast<std::ptrdiff_t>(field_index) * strides_[0],
                                tensor_strides());
    }

    /**
     * @brief Borrow one component across the field as a contiguous scalar span.
     * @param indices Tensor component indices; omit them for scalar fields.
     * @return Span of size() elements, preserving T's constness.
     * @throws std::invalid_argument If the field-axis stride is not one.
     * @pre Component indices are in bounds, including for an empty field.
     *
     * Host-only accessor. No data is copied and no SIMD alignment is assumed.
     * The span borrows the same storage as this view. Padding between component
     * blocks is supported; padding between successive field entries is not.
     */
    template <std::integral... Indices>
        requires(sizeof...(Indices) == rank)
    [[nodiscard]] constexpr std::span<T> component(Indices... indices) const
    {
        if (strides_[0] != 1)
            throw std::invalid_argument("Component spans require a field-axis stride of one");
        const auto offset = Indexing::offset(tensor_strides(), indices...);
        // Empty views may have null storage; do not perform pointer arithmetic.
        if (empty()) return {};
        return {data_ + offset, field_size_};
    }

    /// @brief Return the number of tensors in the field.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr std::size_t size() const noexcept
    {
        return field_size_;
    }
    /// @brief Return whether the field contains no tensors.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr bool empty() const noexcept
    {
        return field_size_ == 0;
    }
    /// @brief Return the pointer to the logical origin.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr T* data() const noexcept { return data_; }
    /// @brief Return all strides, beginning with the runtime field-axis stride.
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr const strides_type& strides() const noexcept
    {
        return strides_;
    }

   private:
    [[nodiscard]] LIBEWALD_HOST_DEVICE static constexpr strides_type contiguous_strides() noexcept
    {
        strides_type result{};
        result[0]                   = static_cast<std::ptrdiff_t>(tensor_size);
        const auto component_stride = Indexing::contiguous_strides();
        for (std::size_t axis = 0; axis != rank; ++axis)
        {
            result[axis + 1] = component_stride[axis];
        }
        return result;
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr typename tensor_view_type::strides_type
    tensor_strides() const noexcept
    {
        typename tensor_view_type::strides_type result{};
        for (std::size_t axis = 0; axis != rank; ++axis)
        {
            result[axis] = strides_[axis + 1];
        }
        return result;
    }

    T*           data_;
    std::size_t  field_size_;
    strides_type strides_;
};

/**
 * @brief Owning runtime-sized field of contiguous fixed-shape tensors.
 * @tparam T Unqualified element type. Elements are value-initialized.
 * @tparam Extents Compile-time shape of each tensor in the field.
 *
 * Storage is contiguous and row-major with the field axis first. Use
 * ``TensorFieldView`` to describe external storage with padding, alignment, or
 * alternative layouts.
 */
template <class T, std::size_t... Extents>
class TensorField
{
    using Indexing = libewald::detail::TensorIndexing<Extents...>;
    static_assert(!std::is_const_v<T> && !std::is_volatile_v<T>);

   public:
    /// Stored element type.
    using value_type = T;
    /// Mutable view of this field.
    using view_type = TensorFieldView<T, Extents...>;
    /// Read-only view of this field.
    using const_view_type = TensorFieldView<const T, Extents...>;

    /// Number of axes in each tensor, excluding the runtime field axis.
    static constexpr std::size_t rank = Indexing::rank;
    /// Number of logical components in each tensor.
    static constexpr std::size_t tensor_size = Indexing::size;
    /// Compile-time shape of each tensor.
    static constexpr std::array<std::size_t, rank> extents = Indexing::extents;

    /// @brief Construct an empty field.
    TensorField() = default;

    /**
     * @brief Construct a value-initialized field.
     * @param field_size Number of tensors in the field.
     * @throws std::length_error If the required component count overflows size_t.
     */
    explicit TensorField(std::size_t field_size) : data_(checked_component_count(field_size)) {}

    /// @brief Return the number of tensors in the field.
    [[nodiscard]] std::size_t size() const noexcept { return data_.size() / tensor_size; }
    /// @brief Return whether the field contains no tensors.
    [[nodiscard]] bool empty() const noexcept { return data_.empty(); }
    /// @brief Return the number of tensors that fit without reallocating.
    [[nodiscard]] std::size_t capacity() const noexcept { return data_.capacity() / tensor_size; }

    /** @brief Resize and value-initialize the field. */
    void resize(std::size_t field_size) { data_.resize(checked_component_count(field_size)); }

    /** @brief Reserve storage for at least ``field_capacity`` tensors. */
    void reserve(std::size_t field_capacity)
    {
        data_.reserve(checked_component_count(field_capacity));
    }

    /// @brief Return the contiguous component storage.
    [[nodiscard]] T* data() & noexcept { return data_.data(); }
    /// @brief Return read-only contiguous component storage.
    [[nodiscard]] const T* data() const& noexcept { return data_.data(); }
    T*                     data() &&      = delete;
    const T*               data() const&& = delete;

    /// @brief Borrow one mutable tensor from the field.
    [[nodiscard]] TensorView<T, Extents...> operator[](std::size_t field_index) noexcept
    {
        return view()[field_index];
    }
    /// @brief Borrow one read-only tensor from the field.
    [[nodiscard]] TensorView<const T, Extents...> operator[](std::size_t field_index) const noexcept
    {
        return view()[field_index];
    }

    /// @brief Access a mutable component using a field index followed by tensor indices.
    template <std::integral... Indices>
        requires(sizeof...(Indices) == rank)
    T& operator()(std::size_t field_index, Indices... indices) noexcept
    {
        return view()(field_index, indices...);
    }
    /// @brief Access a read-only component using a field index followed by tensor indices.
    template <std::integral... Indices>
        requires(sizeof...(Indices) == rank)
    const T& operator()(std::size_t field_index, Indices... indices) const noexcept
    {
        return view()(field_index, indices...);
    }

    /// @brief Borrow a mutable field view.
    [[nodiscard]] view_type view() & noexcept { return view_type(data(), size()); }
    /// @brief Borrow a read-only field view.
    [[nodiscard]] const_view_type view() const& noexcept { return const_view_type(data(), size()); }
    view_type                     view() &&      = delete;
    const_view_type               view() const&& = delete;

   private:
    [[nodiscard]] static std::size_t checked_component_count(std::size_t field_size)
    {
        if (field_size > std::numeric_limits<std::size_t>::max() / tensor_size)
        {
            throw std::length_error("TensorField component count exceeds size_t");
        }
        return field_size * tensor_size;
    }

    std::vector<T> data_;
};

namespace detail
{
/// @brief Identify owning tensor fields and tensor field views.
template <class T>
struct IsTensorFieldArgument : std::false_type
{
};

template <class T, std::size_t... Extents>
struct IsTensorFieldArgument<TensorField<T, Extents...>> : std::true_type
{
};

template <class T, std::size_t... Extents>
struct IsTensorFieldArgument<TensorFieldView<T, Extents...>> : std::true_type
{
};

/// @brief Owning tensor field or tensor field view accepted by field algorithms.
template <class T>
concept TensorFieldArgument = IsTensorFieldArgument<std::remove_cvref_t<T>>::value;

// Borrow owners, while retaining the layout and constness of existing views.
template <TensorFieldArgument Field>
auto borrow_field(const Field& field)
{
    if constexpr (requires { field.view(); })
        return field.view();
    else
        return field;
}

/// @brief Check that a field's component type and shape match a tensor type.
template <TensorFieldArgument Field, class TensorType>
consteval bool field_matches_tensor()
{
    using field_type  = std::remove_cvref_t<Field>;
    using tensor_type = std::remove_cvref_t<TensorType>;
    if constexpr (field_type::rank != tensor_type::rank ||
                  !std::same_as<typename field_type::value_type, typename tensor_type::value_type>)
    {
        return false;
    }
    else
    {
        for (std::size_t axis = 0; axis != field_type::rank; ++axis)
        {
            if (field_type::extents[axis] != tensor_type::extents[axis])
            {
                return false;
            }
        }
        return true;
    }
}

/// @brief Form a tensor field from the element type and shape of a tensor.
template <class TensorType, std::size_t... Axes>
auto field_for_tensor(std::index_sequence<Axes...>)
    -> TensorField<typename TensorType::value_type, TensorType::extents[Axes]...>;

template <class TensorType>
using field_for_tensor_t =
    decltype(field_for_tensor<TensorType>(std::make_index_sequence<TensorType::rank>{}));

/// @brief Form a mutable field view from the element type and shape of a tensor.
template <class TensorType, std::size_t... Axes>
auto field_view_for_tensor(std::index_sequence<Axes...>)
    -> TensorFieldView<typename TensorType::value_type, TensorType::extents[Axes]...>;

template <class TensorType>
using field_view_for_tensor_t =
    decltype(field_view_for_tensor<TensorType>(std::make_index_sequence<TensorType::rank>{}));
}  // namespace detail

}  // namespace libewald
