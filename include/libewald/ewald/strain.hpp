#pragma once

/** @file ewald/strain.hpp
 * @brief Field response to A'=(I+epsilon)A at fixed fractional positions,
 * Cartesian sources, and kernel parameters. This is a field derivative;
 * energy signs, pair-counting factors, and moment responses belong to the caller.
 */
#include <array>
#include <libewald/core/kernel.hpp>
#include <utility>

namespace libewald
{
/** Analytic cell response. Reciprocal maps include the derivative of 1/V,
 * while the ordinary outer 1/V remains the evaluator's responsibility.
 * Real-space hooks return source-contracted fields. Self and reciprocal
 * hooks prepare maps that own their application rules.
 */
template <class Kernel>
concept StrainKernel =
    EwaldKernel<Kernel> && requires(const Kernel&                                         kernel,
                                    const typename Kernel::coordinate_type&               r,
                                    const typename Kernel::source_type&                   source,
                                    const typename Kernel::zero_mode_context_type&        context,
                                    std::size_t                                           a,
                                    std::size_t                                           b,
                                    detail::kernel_output_t<typename Kernel::result_type> output) {
        {
            kernel.evaluate_real_space_strain(r, source, a, b)
        } -> std::same_as<typename Kernel::result_type>;
        requires detail::PreparedReciprocalOperator<decltype(kernel.prepare_reciprocal_space_strain(
                                                        r, a, b)),
                                                    typename Kernel::source_type,
                                                    typename Kernel::result_type>;
        { kernel.prepare_self_strain(a, b) } noexcept;
        requires detail::PreparedOperator<decltype(kernel.prepare_self_strain(a, b)),
                                          typename Kernel::source_type,
                                          typename Kernel::result_type>;
        { kernel.zero_mode_strain(context, r, a, b, output) } noexcept -> std::same_as<void>;
    };

namespace detail
{
template <class TensorType, std::size_t... Axes>
auto strain_result(std::index_sequence<Axes...>)
    -> Tensor<typename TensorType::value_type, TensorType::extents[Axes]..., 3, 3>;
template <class TensorType>
using strain_result_t =
    decltype(strain_result<TensorType>(std::make_index_sequence<TensorType::rank>{}));

/// Nine prepared maps, with deformation axes appended after field axes.
/// Aggregate initialization supports maps without a default constructor.
template <class Result, class Map>
struct StrainMaps
{
    std::array<Map, 9> components;

    template <class Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE Result apply(const Source& source) const
    {
        Result result;
        for (std::size_t ab = 0; ab < 9; ++ab)
        {
            const auto field = components[ab].apply(source);
            for (std::size_t c = 0; c < field.size; ++c)
                result.data()[c * 9 + ab] = field.data()[c];
        }
        return result;
    }

    template <class Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE SplitComplexOperator<Result> apply(const Source& sr,
                                                                          const Source& si) const
    {
        SplitComplexOperator<Result> result;
        for (std::size_t ab = 0; ab < 9; ++ab)
        {
            const auto field = components[ab].apply(sr, si);
            for (std::size_t c = 0; c < field.real.size; ++c)
            {
                result.real.data()[c * 9 + ab]      = field.real.data()[c];
                result.imaginary.data()[c * 9 + ab] = field.imaginary.data()[c];
            }
        }
        return result;
    }
};
}  // namespace detail

/** The nine independent derivatives dF/depsilon_ab, with result shape
 * (base result extents..., 3, 3). Sources and zero-mode context retain their
 * base types. Wrap in FieldKernel for direct summation or a prepared mesh plan.
 */
template <StrainKernel Kernel>
class StrainDerivativeKernel
{
    Kernel kernel_;

    template <std::size_t... I>
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_reciprocal_impl(
        const typename Kernel::coordinate_type& k, std::index_sequence<I...>) const
    {
        using Map = decltype(kernel_.prepare_reciprocal_space_strain(k, 0, 0));
        return detail::StrainMaps<result_type, Map>{
            {kernel_.prepare_reciprocal_space_strain(k, I / 3, I % 3)...}};
    }
    template <std::size_t... I>
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_self_impl(
        std::index_sequence<I...>) const noexcept
    {
        using Map = decltype(kernel_.prepare_self_strain(0, 0));
        return detail::StrainMaps<result_type, Map>{{kernel_.prepare_self_strain(I / 3, I % 3)...}};
    }

   public:
    using base_kernel_type       = Kernel;
    using coordinate_type        = typename Kernel::coordinate_type;
    using source_type            = typename Kernel::source_type;
    using result_type            = detail::strain_result_t<typename Kernel::result_type>;
    using zero_mode_context_type = typename Kernel::zero_mode_context_type;

    LIBEWALD_HOST_DEVICE explicit StrainDerivativeKernel(Kernel kernel) : kernel_(std::move(kernel))
    {
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE const Kernel& kernel() const noexcept { return kernel_; }

    template <class Source>
    [[nodiscard]] LIBEWALD_HOST_DEVICE result_type evaluate_real_space(const coordinate_type& r,
                                                                       const Source& source) const
    {
        result_type result;
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b)
            {
                const auto field = kernel_.evaluate_real_space_strain(r, source, a, b);
                for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                    result.data()[c * 9 + a * 3 + b] = field.data()[c];
            }
        return result;
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_reciprocal_space(const coordinate_type& k) const
    {
        return prepare_reciprocal_impl(k, std::make_index_sequence<9>{});
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE auto prepare_self() const noexcept
    {
        return prepare_self_impl(std::make_index_sequence<9>{});
    }
    LIBEWALD_HOST_DEVICE void zero_mode(const zero_mode_context_type&        context,
                                        const coordinate_type&               position,
                                        detail::kernel_output_t<result_type> output) const noexcept
    {
        result_type result;
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b)
            {
                typename Kernel::result_type field;
                kernel_.zero_mode_strain(context, position, a, b, detail::kernel_output(field));
                for (std::size_t c = 0; c < Kernel::result_type::size; ++c)
                    result.data()[c * 9 + a * 3 + b] = field.data()[c];
            }
        detail::write_kernel_output(output, result);
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE bool zero_mode_is_uniform() const noexcept
    {
        return kernel_.zero_mode_is_uniform();
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto source_shape() const noexcept
    {
        return source_type::extents;
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE constexpr auto result_shape() const noexcept
    {
        return result_type::extents;
    }
};
}  // namespace libewald
