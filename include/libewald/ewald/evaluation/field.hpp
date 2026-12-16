#pragma once
/** @file ewald/evaluation/field.hpp
 * @brief Runtime field descriptions and explicit contribution selection.
 */
#include <algorithm>
#include <cstdint>
#include <libewald/core/tensor_field.hpp>
#include <span>
#include <typeindex>
#include <vector>

namespace libewald
{
namespace detail
{
template <class T>
inline constexpr bool allows_empty_context = []
{
    if constexpr (requires { T::empty_context_allowed; })
        return static_cast<bool>(T::empty_context_allowed);
    else
        return false;
}();
}  // namespace detail

/** @brief Select the complete sum or one independently evaluable contribution. */
enum class EwaldStage : std::uint8_t
{
    complete,
    real_space,
    reciprocal_space,
    self,
    zero_mode,
    boundary
};
/** @brief Whether an evaluation replaces or accumulates into its outputs. */
enum class WriteMode : std::uint8_t
{
    overwrite,
    add
};

/** @brief Borrow scalar storage while owning its shape and stride metadata.
 * Shape excludes the particle axis; strides include it and count scalar elements.
 * Construct descriptions outside the evaluation loop: metadata construction can
 * allocate, but evaluating existing descriptions does not. Storage must be
 * accessible to the executor and remain alive until synchronization. Writable
 * components must have distinct addresses; outputs must not overlap any input
 * or another output. The descriptor does not inspect device pointer ownership.
 */
template <class T>
class FieldView
{
   public:
    /// @brief Describe a strided field, retaining metadata but borrowing values.
    FieldView(T*                              data,
              std::size_t                     count,
              std::span<const std::size_t>    shape,
              std::span<const std::ptrdiff_t> strides)
        : data_(data),
          count_(count),
          shape_(shape.begin(), shape.end()),
          strides_(strides.begin(), strides.end())
    {
        if (strides.size() != shape.size() + 1 || (count && !data))
            throw std::invalid_argument("Invalid field pointer or strides");
        if (count > static_cast<std::size_t>(PTRDIFF_MAX))
            throw std::length_error("Field particle count exceeds ptrdiff_t");
        if (std::ranges::find(shape, std::size_t{0}) != shape.end())
            throw std::invalid_argument("Tensor extents must be positive");
    }
    /// @brief Accept an ordinary typed view without requiring an explicit adapter.
    template <class U, std::size_t... N>
        requires std::is_convertible_v<U*, T*>
    FieldView(const TensorFieldView<U, N...>& view)
        : FieldView(view.data(), view.size(), view.extents, view.strides())
    {
    }
    /** @brief Borrow both values and host metadata without allocating.
     * Shape and stride arrays must outlive the description and its use during
     * submission. Numerical executor tasks copy fixed-size strides before return.
     */
    static FieldView borrow(T*                              data,
                            std::size_t                     count,
                            std::span<const std::size_t>    shape,
                            std::span<const std::ptrdiff_t> strides)
    {
        if (strides.size() != shape.size() + 1 || (count && !data))
            throw std::invalid_argument("Invalid borrowed field");
        if (count > static_cast<std::size_t>(PTRDIFF_MAX))
            throw std::length_error("Field count exceeds ptrdiff_t");
        if (std::ranges::find(shape, std::size_t{0}) != shape.end())
            throw std::invalid_argument("Zero tensor extent");
        return FieldView(data, count, shape, strides, Borrowed{});
    }
    /// @brief Borrow the logical origin.
    T* data() const noexcept { return data_; }
    /// @brief Number of particle tensors.
    std::size_t size() const noexcept { return count_; }
    /// @brief Tensor extents, excluding the particle axis.
    std::span<const std::size_t> shape() const noexcept
    {
        return borrowed_ ? borrowed_shape_ : std::span<const std::size_t>(shape_);
    }
    /// @brief Element strides including the particle axis.
    std::span<const std::ptrdiff_t> strides() const noexcept
    {
        return borrowed_ ? borrowed_strides_ : std::span<const std::ptrdiff_t>(strides_);
    }
    /// @brief Recover a typed view after checking its shape.
    template <std::size_t... N>
    TensorFieldView<T, N...> as() const
    {
        using View = TensorFieldView<T, N...>;
        if (!std::ranges::equal(shape(), View::extents))
            throw std::invalid_argument("Field tensor shape does not match the kernel");
        typename View::strides_type strides;
        for (std::size_t i = 0; i < strides.size(); ++i) strides[i] = this->strides()[i];
        return View(data_, count_, strides);
    }

   private:
    struct Borrowed
    {
    };
    FieldView(T*                              data,
              std::size_t                     count,
              std::span<const std::size_t>    shape,
              std::span<const std::ptrdiff_t> strides,
              Borrowed)
        : data_(data),
          count_(count),
          borrowed_(true),
          borrowed_shape_(shape),
          borrowed_strides_(strides)
    {
    }
    T*                              data_;
    std::size_t                     count_;
    std::vector<std::size_t>        shape_;
    std::vector<std::ptrdiff_t>     strides_;
    bool                            borrowed_ = false;
    std::span<const std::size_t>    borrowed_shape_;
    std::span<const std::ptrdiff_t> borrowed_strides_;
};

/** @brief Borrow kernel-specific host boundary data with its exact C++ type.
 * The context is read during evaluate_into, so in-place updates are visible.
 * Rvalues are rejected to prevent a dangling reference. It need only remain
 * alive until submission returns: kernels capture the evaluated zero-mode value.
 */
class ContextView
{
   public:
    /// @brief No context; valid only for an empty, default-constructible context type.
    ContextView() = default;
    /// @brief Borrow an lvalue context, without copying or allocating.
    template <class T>
        requires(std::is_lvalue_reference_v<T&&> &&
                 !std::same_as<std::remove_cvref_t<T>, ContextView>)
    ContextView(T&& value) : data_(&value), type_(typeid(std::remove_cvref_t<T>))
    {
    }
    /// @brief Recover the exact context type or reject an incompatible binding.
    template <class T>
    const T& as() const
    {
        if constexpr ((std::is_empty_v<T> && std::is_default_constructible_v<T>) ||
                      detail::allows_empty_context<T>)
        {
            static const T empty{};
            if (!data_) return empty;
        }
        if (!data_ || type_ != typeid(T))
            throw std::invalid_argument("Zero-mode context type does not match the kernel");
        return *static_cast<const T*>(data_);
    }

   private:
    const void*     data_ = nullptr;
    std::type_index type_{typeid(void)};
};

/** @brief Pair one output view with its boundary context, in kernel order. */
template <class Real>
struct FieldOutput
{
    FieldView<Real> field;    ///< Borrowed writable storage, owned shape metadata.
    ContextView     context;  ///< Borrowed context, needed for complete/zero/boundary evaluations.
};
namespace detail
{
template <class T>
struct RuntimeField;
template <class Real, std::size_t... N>
struct RuntimeField<Tensor<Real, N...>>
{
    template <class T>
    static auto view(const FieldView<T>& f)
    {
        return f.template as<N...>();
    }
};
}  // namespace detail
}  // namespace libewald
