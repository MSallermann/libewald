#pragma once

/**
 * @file self_correction.hpp
 * @brief Removal of reciprocal-space self interactions from an Ewald sum.
 */

#include <concepts>
#include <cstddef>
#include <libewald/detail/kernel_contraction.hpp>
#include <libewald/execution.hpp>
#include <libewald/kernel.hpp>
#include <libewald/tensor_contraction.hpp>
#include <libewald/tensor_field.hpp>
#include <stdexcept>

namespace libewald
{

namespace detail
{
/// @brief Kernel whose self operator can be applied by tensor contraction.
template <class Kernel>
concept SelfCorrectionKernel =
    EwaldKernel<Kernel> && TensorArgument<typename Kernel::result_type> &&
    KernelOperatorContractible<Kernel,
                               typename Kernel::self_operator_type,
                               typename Kernel::source_type>;
}  // namespace detail

/**
 * @brief Evaluate the reciprocal-space self-interaction correction.
 * @tparam Kernel Analytical Ewald kernel compatible with tensor contraction.
 * @tparam SourceField Owning field or field view matching the kernel source type.
 * @tparam Executor Loop executor used for the particle-wise correction.
 * @param kernel Analytical kernel containing the Ewald splitting parameters.
 * @param sources Tensor field of source values carried by the particles.
 * @param results Caller-owned output field, one result tensor per source.
 * @param executor Loop executor used for the particle-wise correction.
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
template <detail::SelfCorrectionKernel Kernel,
          detail::TensorFieldArgument  SourceField,
          HostExecutionPolicy          Executor>
    requires(detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
void self_correction_into(const Kernel&                                                 kernel,
                          const SourceField&                                            sources,
                          detail::field_view_for_tensor_t<typename Kernel::result_type> results,
                          const Executor&                                               executor)
{
    using result_type = typename Kernel::result_type;
    if (sources.size() != results.size())
    {
        throw std::invalid_argument("Source and result counts must match");
    }
    if (sources.empty())
    {
        return;
    }

    const auto self_operator  = kernel.self();
    const auto result_offsets = detail::logical_offsets<0, result_type::rank>(results[0]);

    executor.for_each_worker(
        sources.size(),
        [&](std::size_t particle, std::size_t worker)
        {
            static_cast<void>(worker);
            const auto self_interaction =
                detail::contract_with_kernel(kernel, self_operator, sources[particle]);
            auto correction = results[particle];
            for (std::size_t component = 0; component < result_type::size; ++component)
            {
                correction.data()[result_offsets[component]] = -self_interaction.data()[component];
            }
        });
}

}  // namespace libewald
