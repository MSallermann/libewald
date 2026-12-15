#pragma once

/**
 * @file core/real_space_tile.hpp
 * @brief Executor-neutral views and dispatch for tiled real-space evaluation.
 */

#include <cassert>
#include <concepts>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor_field.hpp>
#include <span>
#include <utility>

namespace libewald
{
namespace detail
{
template <class TensorType, std::size_t... Axes>
auto const_field_view_for_tensor(std::index_sequence<Axes...>)
    -> TensorFieldView<const typename TensorType::value_type, TensorType::extents[Axes]...>;

template <class TensorType>
using const_field_view_for_tensor_t =
    decltype(const_field_view_for_tensor<TensorType>(std::make_index_sequence<TensorType::rank>{}));

template <class Kernel>
using real_space_source_factors_type_t = typename Kernel::real_space_source_factors_type;

template <class Kernel>
using real_space_source_factors_view_t =
    detail::field_view_for_tensor_t<real_space_source_factors_type_t<Kernel>>;

template <class Kernel>
using const_real_space_source_factors_view_t =
    detail::const_field_view_for_tensor_t<real_space_source_factors_type_t<Kernel>>;
}  // namespace detail

/**
 * @brief A regular tile of independent real-space pair evaluations.
 *
 * The runtime field axis is the pair axis.  A tile supplied by an evaluator
 * has unit stride on that axis, so each component can be consumed as a
 * contiguous particle stream.  The tensor axes may retain padding.  The type
 * deliberately contains scalar tensor views rather than SIMD or CUDA types;
 * an executor can provide a representation suited to its execution model.
 */
template <class Coordinate, class Source, class Result>
struct RealSpaceTile
{
    using coordinate_type = Coordinate;
    using source_type     = Source;
    using result_type     = Result;

    using coordinate_view = detail::const_field_view_for_tensor_t<Coordinate>;
    using source_view     = detail::const_field_view_for_tensor_t<Source>;
    using result_view     = detail::field_view_for_tensor_t<Result>;

    coordinate_view displacements;
    source_view     sources;
    result_view     results;

    [[nodiscard]] LIBEWALD_HOST_DEVICE std::size_t size() const noexcept
    {
        return displacements.size();
    }
};

/**
 * @brief Mapping from a pair in a prepared tile to a source factor.
 *
 * A source can occur in many pair evaluations.  The mapping lets an executor
 * prepare each source factor once and gather it for every pair that uses it.
 */
class RealSpaceSourceIndexView
{
   public:
    LIBEWALD_HOST_DEVICE constexpr RealSpaceSourceIndexView(const std::size_t* indices,
                                                            std::size_t        size,
                                                            std::ptrdiff_t     stride = 1) noexcept
        : indices_(indices), size_(size), stride_(stride)
    {
        assert(indices != nullptr || size == 0);
        assert(stride != 0);
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr std::size_t size() const noexcept { return size_; }

    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr const std::size_t* data() const noexcept
    {
        return indices_;
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr std::ptrdiff_t stride() const noexcept
    {
        return stride_;
    }

    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr std::size_t operator[](
        std::size_t pair) const noexcept
    {
        assert(pair < size_);
        return indices_[static_cast<std::ptrdiff_t>(pair) * stride_];
    }

   private:
    const std::size_t* indices_;
    std::size_t        size_;
    std::ptrdiff_t     stride_;
};

namespace detail
{
template <class Kernel>
using real_space_tile_for_kernel_t = RealSpaceTile<typename Kernel::coordinate_type,
                                                   typename Kernel::source_type,
                                                   typename Kernel::result_type>;

}  // namespace detail

/** A kernel-provided evaluator for the executor's regular pair tile. */
template <class Kernel>
concept RealSpaceTileKernel =
    EwaldKernel<Kernel> &&
    requires(const Kernel& kernel, const detail::real_space_tile_for_kernel_t<Kernel>& tile) {
        { kernel.evaluate_real_space_tile(tile) } -> std::same_as<void>;
    };

/**
 * @brief A kernel can prepare source factors for a complete source tile.
 *
 * Source factors are the representation and normalization expected by the
 * real-space contraction.  They are distinct from the caller-facing
 * ``source_type`` so a kernel can cache a packed representation, for example
 * converting tesseral coefficients to packed symmetric Cartesian factors once
 * before those sources are used in many pair tiles.
 */
template <class Kernel>
concept RealSpaceSourcePreparationKernel =
    EwaldKernel<Kernel> && requires { typename Kernel::real_space_source_factors_type; } &&
    requires(const Kernel&                                                              kernel,
             const detail::const_field_view_for_tensor_t<typename Kernel::source_type>& sources,
             detail::real_space_source_factors_view_t<Kernel>                           factors) {
        { kernel.prepare_real_space_source_tile(sources, factors) } noexcept -> std::same_as<void>;
    };

/** A kernel can contract a pair tile using source factors prepared in a prior pass. */
template <class Kernel>
concept RealSpacePreparedTileKernel =
    EwaldKernel<Kernel> && RealSpaceSourcePreparationKernel<Kernel> &&
    requires(const Kernel& kernel,
             const detail::const_field_view_for_tensor_t<typename Kernel::coordinate_type>&
                                                                           displacements,
             const detail::const_real_space_source_factors_view_t<Kernel>& factors,
             RealSpaceSourceIndexView                                      source_indices,
             detail::field_view_for_tensor_t<typename Kernel::result_type> results) {
        {
            kernel.evaluate_real_space_prepared_tile(
                displacements, factors, source_indices, results)
        } noexcept -> std::same_as<void>;
    };

namespace detail
{
/** Whether host real-space submission can use a regular pair tile. */
template <class Kernel>
concept HostRealSpaceTileKernel = RealSpaceTileKernel<Kernel> && requires(const Kernel& kernel) {
    { kernel.preferred_real_space_tile_size() } noexcept -> std::same_as<std::size_t>;
};

/** Writable native derivative components for one real-space tile. */
template <class Real>
struct DerivativeTileOutput
{
    template <std::size_t Order>
    std::span<Real> operator()(std::size_t component) const;
};

}  // namespace detail

/** A kernel can evaluate all requested spatial derivative orders in one tile. */
template <class Kernel, std::size_t MaxOrder>
concept RealSpaceDerivativeTileKernel =
    EwaldKernel<Kernel> &&
    requires(const Kernel&                                                           kernel,
             detail::const_field_view_for_tensor_t<typename Kernel::coordinate_type> displacements,
             detail::const_field_view_for_tensor_t<typename Kernel::source_type>     sources,
             detail::DerivativeTileOutput<typename Kernel::coordinate_type::value_type> output) {
        { kernel.preferred_real_space_tile_size() } noexcept -> std::same_as<std::size_t>;
        {
            kernel.template evaluate_real_space_derivatives_tile<MaxOrder>(
                displacements, sources, output)
        } -> std::same_as<void>;
    };

namespace detail
{

/**
 * @brief Select the host tile capacity advertised by a kernel.
 *
 * The tile size is a scheduling hint, not a hardware vector width.  A tile
 * kernel must accept any count, including zero and a final partial tile.
 */
template <class Kernel>
[[nodiscard]] std::size_t preferred_real_space_tile_size(const Kernel& kernel) noexcept
{
    static_assert(HostRealSpaceTileKernel<Kernel>);
    return kernel.preferred_real_space_tile_size();
}

/**
 * @brief Evaluate a pair tile through the kernel's tile capability.
 */
template <class Kernel>
void evaluate_real_space_tile(
    const Kernel&                                                                  kernel,
    const detail::const_field_view_for_tensor_t<typename Kernel::coordinate_type>& displacements,
    const detail::const_field_view_for_tensor_t<typename Kernel::source_type>&     sources,
    const detail::field_view_for_tensor_t<typename Kernel::result_type>&           results)
{
    static_assert(libewald::RealSpaceTileKernel<Kernel>);
    assert(displacements.size() == sources.size() && sources.size() == results.size());
    using Tile = detail::real_space_tile_for_kernel_t<Kernel>;
    const Tile tile{displacements, sources, results};
    kernel.evaluate_real_space_tile(tile);
}

/** Prepare one factor value for every source in a source tile. */
template <class Kernel>
void prepare_real_space_source_tile(
    const Kernel&                                                              kernel,
    const detail::const_field_view_for_tensor_t<typename Kernel::source_type>& sources,
    const detail::real_space_source_factors_view_t<Kernel>&                    factors)
{
    static_assert(RealSpaceSourcePreparationKernel<Kernel>);
    assert(sources.size() == factors.size());
    kernel.prepare_real_space_source_tile(sources, factors);
}

/** Evaluate a pair tile from source factors prepared in a prior pass. */
template <class Kernel>
void evaluate_real_space_prepared_tile(
    const Kernel&                                                                  kernel,
    const detail::const_field_view_for_tensor_t<typename Kernel::coordinate_type>& displacements,
    const detail::const_real_space_source_factors_view_t<Kernel>&                  factors,
    RealSpaceSourceIndexView                                                       source_indices,
    const detail::field_view_for_tensor_t<typename Kernel::result_type>&           results)
{
    static_assert(RealSpacePreparedTileKernel<Kernel>);
    assert(displacements.size() == source_indices.size() &&
           source_indices.size() == results.size());
    kernel.evaluate_real_space_prepared_tile(displacements, factors, source_indices, results);
}
}  // namespace detail
}  // namespace libewald
