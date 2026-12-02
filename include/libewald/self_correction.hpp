#pragma once

/**
 * @file self_correction.hpp
 * @brief Removal of reciprocal-space self interactions from an Ewald sum.
 */

#include <concepts>
#include <cstddef>
#include <libewald/kernel.hpp>
#include <libewald/tensor_contraction.hpp>
#include <libewald/tensor_field.hpp>

namespace libewald
{

namespace detail
{
/// @brief Kernel whose self operator can be applied by tensor contraction.
template <class Kernel>
concept SelfCorrectionKernel =
    EwaldKernel<Kernel> && TensorArgument<typename Kernel::self_operator_type> &&
    TensorArgument<typename Kernel::source_type> && TensorArgument<typename Kernel::result_type> &&
    requires(const typename Kernel::self_operator_type& tensor_operator,
             const typename Kernel::source_type&        source) {
        { contract(tensor_operator, source) } -> std::same_as<typename Kernel::result_type>;
    };
}  // namespace detail

/**
 * @brief Evaluate the reciprocal-space self-interaction correction.
 * @tparam Kernel Analytical Ewald kernel compatible with tensor contraction.
 * @tparam SourceField Owning field or field view matching the kernel source type.
 * @param kernel Analytical kernel containing the Ewald splitting parameters.
 * @param sources Tensor field of source values carried by the particles.
 * @return Owning tensor field containing one correction per particle.
 *
 * The reciprocal-space sum includes the interaction of every source with its
 * own smooth long-range field. If ``kernel.self()`` represents that long-range
 * operator at zero displacement, the correction to add to the Ewald result is
 *
 * @f[
 *   y_i^{\mathrm{self}} = -T_\mathrm{lr}(0) : s_i.
 * @f]
 *
 * The minus sign is part of this function rather than ``kernel.self()``. This
 * keeps the kernel method equal to the analytical zero-displacement operator.
 */
template <detail::SelfCorrectionKernel Kernel, detail::TensorFieldArgument SourceField>
    requires(detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto self_correction(const Kernel& kernel, const SourceField& sources)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
{
    using result_type = typename Kernel::result_type;
    detail::field_for_tensor_t<result_type> results(sources.size());
    const auto                              self_operator = kernel.self();

    for (std::size_t particle = 0; particle < sources.size(); ++particle)
    {
        const auto self_interaction = contract(self_operator, sources[particle]);
        auto       correction       = results[particle];
        for (std::size_t component = 0; component < result_type::size; ++component)
        {
            correction.data()[component] = -self_interaction.data()[component];
        }
    }
    return results;
}

}  // namespace libewald
