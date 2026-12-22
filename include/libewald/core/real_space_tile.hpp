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
    libewald::detail::field_view_for_tensor_t<real_space_source_factors_type_t<Kernel>>;

template <class Kernel>
using const_real_space_source_factors_view_t =
    libewald::detail::const_field_view_for_tensor_t<real_space_source_factors_type_t<Kernel>>;
}  // namespace detail

/**
 * @brief Borrowed input and output buffers for a batch of real-space pairs.
 *
 * A tile kernel computes one result tensor for each pair p:
 * @f[
 *   y_p = K_{\mathrm{sr}}(\mathbf{r}_p, s_p),
 *   \qquad 0 \le p < N,\quad N = \mathrm{tile.size()}.
 * @f]
 * Here K_sr is the kernel's real-space evaluation, r_p is displacements[p],
 * s_p is sources[p], and y_p is written to results[p]. For a charge-potential
 * kernel, for example,
 * @f[
 *   y_p = s_p\,\frac{\operatorname{erfc}(\alpha |\mathbf{r}_p|)}{|\mathbf{r}_p|}.
 * @f]
 *
 * Each p identifies an interaction between a target and a source image. Its
 * displacement is target position minus source position, including the periodic
 * image translation selected by the evaluator. sources[p] holds that pair's
 * source data, such as a charge or multipole tensor. A particle can therefore
 * occur in several entries. The evaluator selects pairs and applies the cutoff
 * before packing the tile; afterward it sums the pair results into the target
 * outputs. The current host evaluator packs one target's pairs at a time.
 *
 * All three views have the same N entries. The tile kernel overwrites each
 * results[p] with its pair result. Coordinate, Source and Result describe the
 * tensor shape of one entry; the runtime field index p selects the pair.
 * Evaluator-provided tiles have field-axis stride one: for a fixed component,
 * consecutive pairs occupy consecutive scalar elements. For 3D displacements,
 * the component streams are x0, x1, ..., then y0, y1, ..., then z0, z1, ...,
 * with possible padding between streams. Tensor-component strides must be
 * respected, including in a final tile shorter than the allocated capacity.
 * Kernels must accept any N, including zero and a partial SIMD batch.
 *
 * The views borrow storage owned by the caller, which must remain valid until
 * evaluation completes and be accessible to the executing backend. They expose
 * scalar elements; a kernel may process several pairs at once using SIMD.
 */
template <class Coordinate, class Source, class Result>
struct RealSpaceTile
{
    using coordinate_type = Coordinate;
    using source_type     = Source;
    using result_type     = Result;

    using coordinate_view = libewald::detail::const_field_view_for_tensor_t<Coordinate>;
    using source_view     = libewald::detail::const_field_view_for_tensor_t<Source>;
    using result_view     = libewald::detail::field_view_for_tensor_t<Result>;

    /// Read-only displacement vector for each pair, including its periodic image.
    coordinate_view displacements;
    /// Read-only source tensor for each pair; sources may be repeated across pairs.
    source_view sources;
    /// Writable result tensor for each pair, filled by the tile kernel.
    result_view results;

    [[nodiscard]] LIBEWALD_HOST_DEVICE std::size_t size() const noexcept
    {
        return displacements.size();
    }
};

/**
 * @brief Borrowed lookup table selecting the prepared source tensor for each pair.
 *
 * Let F_j = P(s_j) be the factor tensor prepared from source s_j by the kernel's
 * source-preparation operation P. A prepared tile evaluates pair p as
 * @f[
 *   j_p = \mathrm{source\_indices}[p],\qquad
 *   y_p = K_{\mathrm{sr}}^{\mathrm{prepared}}(\mathbf{r}_p, F_{j_p}).
 * @f]
 * Thus source_indices[p] selects an entire tensor from the factors view passed
 * to evaluate_real_space_prepared_tile(). The displacement and output are
 * indexed by p; the prepared factors are indexed by j_p. Factor tensors hold
 * the kernel's reusable source representation, such as converted multipole
 * coefficients.
 *
 * For example, the index sequence {2, 0, 2} assigns factors[2] to pairs 0 and 2,
 * and factors[0] to pair 1. Pairs 0 and 2 have their own displacements and output
 * slots while sharing the same prepared source tensor. This permits preparing
 * each source once and reusing its factors across targets and periodic images.
 *
 * size() is the number of pairs. operator[](p) reads indices[p * stride], where
 * stride is a nonzero signed stride measured in std::size_t elements; it defaults
 * to one for a contiguous index array. Each stored index must be within the
 * supplied factors view. The caller owns the index storage and must keep it
 * valid and accessible to the executing backend until evaluation completes.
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
    requires(const Kernel&                                                 kernel,
             const libewald::detail::real_space_tile_for_kernel_t<Kernel>& tile) {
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
    requires(const Kernel& kernel,
             const libewald::detail::const_field_view_for_tensor_t<typename Kernel::source_type>&
                                                                        sources,
             libewald::detail::real_space_source_factors_view_t<Kernel> factors) {
        { kernel.prepare_real_space_source_tile(sources, factors) } noexcept -> std::same_as<void>;
    };

/** A kernel can contract a pair tile using source factors prepared in a prior pass. */
template <class Kernel>
concept RealSpacePreparedTileKernel =
    EwaldKernel<Kernel> && RealSpaceSourcePreparationKernel<Kernel> &&
    requires(
        const Kernel& kernel,
        const libewald::detail::const_field_view_for_tensor_t<typename Kernel::coordinate_type>&
                                                                                displacements,
        const libewald::detail::const_real_space_source_factors_view_t<Kernel>& factors,
        RealSpaceSourceIndexView                                                source_indices,
        libewald::detail::field_view_for_tensor_t<typename Kernel::result_type> results) {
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
    requires(const Kernel& kernel,
             libewald::detail::const_field_view_for_tensor_t<typename Kernel::coordinate_type>
                 displacements,
             libewald::detail::const_field_view_for_tensor_t<typename Kernel::source_type> sources,
             libewald::detail::DerivativeTileOutput<typename Kernel::coordinate_type::value_type>
                 output) {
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
    const Kernel& kernel,
    const libewald::detail::const_field_view_for_tensor_t<typename Kernel::coordinate_type>&
        displacements,
    const libewald::detail::const_field_view_for_tensor_t<typename Kernel::source_type>& sources,
    const libewald::detail::field_view_for_tensor_t<typename Kernel::result_type>&       results)
{
    static_assert(libewald::RealSpaceTileKernel<Kernel>);
    assert(displacements.size() == sources.size() && sources.size() == results.size());
    using Tile = libewald::detail::real_space_tile_for_kernel_t<Kernel>;
    const Tile tile{displacements, sources, results};
    kernel.evaluate_real_space_tile(tile);
}

/** Prepare one factor value for every source in a source tile. */
template <class Kernel>
void prepare_real_space_source_tile(
    const Kernel&                                                                        kernel,
    const libewald::detail::const_field_view_for_tensor_t<typename Kernel::source_type>& sources,
    const libewald::detail::real_space_source_factors_view_t<Kernel>&                    factors)
{
    static_assert(RealSpaceSourcePreparationKernel<Kernel>);
    assert(sources.size() == factors.size());
    kernel.prepare_real_space_source_tile(sources, factors);
}

/** Evaluate a pair tile from source factors prepared in a prior pass. */
template <class Kernel>
void evaluate_real_space_prepared_tile(
    const Kernel& kernel,
    const libewald::detail::const_field_view_for_tensor_t<typename Kernel::coordinate_type>&
                                                                                   displacements,
    const libewald::detail::const_real_space_source_factors_view_t<Kernel>&        factors,
    RealSpaceSourceIndexView                                                       source_indices,
    const libewald::detail::field_view_for_tensor_t<typename Kernel::result_type>& results)
{
    static_assert(RealSpacePreparedTileKernel<Kernel>);
    assert(displacements.size() == source_indices.size() &&
           source_indices.size() == results.size());
    kernel.evaluate_real_space_prepared_tile(displacements, factors, source_indices, results);
}
}  // namespace detail
}  // namespace libewald
