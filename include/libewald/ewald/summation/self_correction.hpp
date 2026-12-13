#pragma once

/**
 * @file ewald/summation/self_correction.hpp
 * @brief Removal of reciprocal-space self interactions from an Ewald sum.
 */

#include <concepts>
#include <cstddef>
#include <libewald/core/kernel.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/detail/kernel_contraction.hpp>
#include <libewald/execution/memory.hpp>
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

// Uniform operators are evaluated once on the host. CUDA captures their values;
// synchronous host execution can borrow them. Particle tensors stay in place.
template <class Kernel,
          class Sources,
          class Results,
          class Executor,
          bool Add,
          class Layout = NoPreparedContractionLayout>
struct SelfAndZeroCorrection
{
    using Memory = ExecutionMemory<Executor>;
    typename Memory::template Capture<Kernel>                              kernel;
    typename Memory::template Capture<typename Kernel::self_operator_type> self_operator;
    typename Memory::template Capture<typename Kernel::result_type>        zero_value;
    Sources                                                                sources;
    Results                                                                results;
    Layout                                                                 layout;

    LIBEWALD_HOST_DEVICE void operator()(std::size_t particle) const
    {
        using Result          = typename Kernel::result_type;
        const auto self_value = [&]
        {
            if constexpr (std::same_as<Layout, NoPreparedContractionLayout>)
                return contract_with_kernel(kernel, self_operator, sources[particle]);
            else
                return contract_with_kernel(kernel, self_operator, sources[particle], layout);
        }();
        auto       result       = results[particle];
        const auto offsets      = logical_offsets<0, Result::rank>(result);
        const auto zero_offsets = logical_offsets<0, Result::rank>(zero_value);
        for (std::size_t c = 0; c < Result::size; ++c)
        {
            const auto value = -self_value.data()[c] + zero_value.data()[zero_offsets[c]];
            if constexpr (Add)
                result.data()[offsets[c]] += value;
            else
                result.data()[offsets[c]] = value;
        }
    }
};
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
 * own smooth long-range field. If ``kernel.self(output)`` represents that long-range
 * operator at zero displacement, the correction to add to the Ewald result is
 *
 * @f[
 *   y_i^{\mathrm{self}} = -T_\mathrm{lr}(0) : s_i.
 * @f]
 *
 * The minus sign is part of this function rather than ``kernel.self(output)``. This
 * keeps the kernel method equal to the analytical zero-displacement operator.
 * Evaluation overwrites results. The self operator is evaluated once on the
 * host; CUDA copies it into the queued task. Keep source/output storage alive
 * until executor.synchronize(); inputs must not alias outputs.
 */
template <detail::SelfCorrectionKernel Kernel,
          detail::TensorFieldArgument  SourceField,
          ExecutionPolicy              Executor>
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

    typename Kernel::self_operator_type self_operator;
    kernel.self(detail::kernel_output(self_operator));
    const result_type zero{};
    const auto        source_view = detail::borrow_field(sources);
    if constexpr (detail::TensorArgument<typename Kernel::self_operator_type>)
    {
        using Layout =
            TensorContractionLayout<typename Kernel::self_operator_type, decltype(source_view[0])>;
        const auto layout = make_contraction_layout(self_operator, source_view[0]);
        executor.for_each(sources.size(),
                          detail::SelfAndZeroCorrection<Kernel,
                                                        decltype(source_view),
                                                        decltype(results),
                                                        Executor,
                                                        false,
                                                        Layout>{
                              kernel, self_operator, zero, source_view, results, layout});
    }
    else
    {
        executor.for_each(sources.size(),
                          detail::SelfAndZeroCorrection<Kernel,
                                                        decltype(source_view),
                                                        decltype(results),
                                                        Executor,
                                                        false>{
                              kernel, self_operator, zero, source_view, results, {}});
    }
}

}  // namespace libewald
