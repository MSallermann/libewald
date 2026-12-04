#pragma once

/**
 * @file reciprocal_space.hpp
 * @brief Direct evaluation of the nonzero reciprocal-space Ewald sum.
 */

#include <cmath>
#include <concepts>
#include <cstddef>
#include <libewald/detail/kernel_contraction.hpp>
#include <libewald/direct/workspace.hpp>
#include <libewald/execution.hpp>
#include <libewald/kernel.hpp>
#include <libewald/lattice_vectors.hpp>
#include <libewald/periodic_cell.hpp>
#include <libewald/tensor_contraction.hpp>
#include <libewald/tensor_field.hpp>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace libewald
{
namespace detail
{
template <class Kernel, class Operator, class Source>
concept RealReciprocalOperator = KernelOperatorContractible<Kernel, Operator, Source>;

template <class Kernel, class Operator, class Source>
concept SplitComplexReciprocalOperator =
    SplitComplexOperatorType<Operator> &&
    KernelOperatorContractible<Kernel, split_complex_operator_component_t<Operator>, Source>;

/// @brief Kernel with a reciprocal operator applicable by tensor contraction.
template <class Kernel>
concept ReciprocalSpaceSummationKernel =
    EwaldKernel<Kernel> && std::floating_point<detail::kernel_scalar_t<Kernel>> &&
    std::same_as<detail::kernel_scalar_t<Kernel>, typename Kernel::source_type::value_type> &&
    std::same_as<detail::kernel_scalar_t<Kernel>, typename Kernel::result_type::value_type> &&
    std::same_as<typename Kernel::coordinate_type, Tensor<detail::kernel_scalar_t<Kernel>, 3>> &&
    TensorArgument<typename Kernel::source_type> && TensorArgument<typename Kernel::result_type> &&
    std::floating_point<typename Kernel::source_type::value_type> &&
    std::floating_point<typename Kernel::result_type::value_type> &&
    std::default_initializable<typename Kernel::source_type> &&
    (RealReciprocalOperator<Kernel,
                            typename Kernel::reciprocal_space_operator_type,
                            typename Kernel::source_type> ||
     SplitComplexReciprocalOperator<Kernel,
                                    typename Kernel::reciprocal_space_operator_type,
                                    typename Kernel::source_type>);

/** @brief Apply a purely real reciprocal operator to a complex structure factor. */
template <class Kernel, class Operator, TensorArgument Source>
[[nodiscard]] LIBEWALD_HOST_DEVICE auto apply_reciprocal_operator(const Kernel&   kernel,
                                                                  const Operator& tensor_operator,
                                                                  const Source&   structure_real,
                                                                  const Source& structure_imaginary)
{
    using result_type = typename Kernel::result_type;
    return SplitComplexOperator<result_type>{
        .real      = contract_with_kernel(kernel, tensor_operator, structure_real),
        .imaginary = contract_with_kernel(kernel, tensor_operator, structure_imaginary),
    };
}

/** @brief Apply a split-complex reciprocal operator to a complex structure factor. */
template <class Kernel, SplitComplexOperatorType Operator, TensorArgument Source>
[[nodiscard]] LIBEWALD_HOST_DEVICE auto apply_reciprocal_operator(const Kernel&   kernel,
                                                                  const Operator& tensor_operator,
                                                                  const Source&   structure_real,
                                                                  const Source& structure_imaginary)
{
    using operator_type = std::remove_cvref_t<Operator>;
    using result_type   = typename Kernel::result_type;
    SplitComplexOperator<result_type> result;

    if constexpr (operator_type::has_real_part)
    {
        result.real      = contract_with_kernel(kernel, tensor_operator.real, structure_real);
        result.imaginary = contract_with_kernel(kernel, tensor_operator.real, structure_imaginary);
    }
    if constexpr (operator_type::has_imaginary_part)
    {
        const auto imaginary_imaginary =
            contract_with_kernel(kernel, tensor_operator.imaginary, structure_imaginary);
        const auto imaginary_real =
            contract_with_kernel(kernel, tensor_operator.imaginary, structure_real);
        for (std::size_t component = 0; component < result_type::size; ++component)
        {
            result.real.data()[component] -= imaginary_imaginary.data()[component];
            result.imaginary.data()[component] += imaginary_real.data()[component];
        }
    }
    return result;
}

/// @brief Cartesian dot product used to form reciprocal-space phases.
template <std::floating_point Real, TensorArgument Position>
LIBEWALD_HOST_DEVICE Real reciprocal_phase(const Tensor<Real, 3>& wavevector,
                                           const Position&        position) noexcept
{
    Real phase = 0;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        phase += wavevector(axis) * position(axis);
    }
    return phase;
}

// A source reduction produces one complex structure factor per wavevector.
// Finish decides whether to store it for several channels or immediately apply
// one kernel. The executor owns the per-worker/per-lane accumulator storage.
template <class Source, class Positions, class Sources, class Finish>
struct StructureFactorReduction
{
    using Real       = typename Source::value_type;
    using value_type = Tensor<Real, 2, Source::size>;
    const Tensor<Real, 3>* wavevectors;
    Positions              positions;
    Sources                sources;
    Finish                 finish;

    LIBEWALD_HOST_DEVICE void accumulate(std::size_t mode,
                                         std::size_t particle,
                                         value_type& value) const
    {
        const Real phase  = reciprocal_phase(wavevectors[mode], positions[particle]);
        const Real cosine = std::cos(phase), sine = std::sin(phase);
        const auto source  = sources[particle];
        const auto offsets = logical_offsets<0, Source::rank>(source);
        for (std::size_t c = 0; c < Source::size; ++c)
        {
            value(0, c) += source.data()[offsets[c]] * cosine;
            value(1, c) -= source.data()[offsets[c]] * sine;
        }
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t mode, const value_type& value) const
    {
        Source real, imaginary;
        for (std::size_t c = 0; c < Source::size; ++c)
        {
            real.data()[c]      = value(0, c);
            imaginary.data()[c] = value(1, c);
        }
        finish(mode, real, imaginary);
    }
};

template <class Kernel, class Executor>
struct StoreReciprocalMode
{
    typename ExecutionStorage<Executor>::template Capture<Kernel> kernel;
    const typename Kernel::coordinate_type*                       wavevectors;
    SplitComplexOperator<typename Kernel::result_type>*           modes;
    LIBEWALD_HOST_DEVICE void operator()(std::size_t                         mode,
                                         const typename Kernel::source_type& real,
                                         const typename Kernel::source_type& imaginary) const
    {
        modes[mode] = apply_reciprocal_operator(
            kernel, kernel.reciprocal_space(wavevectors[mode]), real, imaginary);
    }
};

template <class Source>
struct StoreStructureFactor
{
    SplitComplexOperator<Source>* factors;
    LIBEWALD_HOST_DEVICE void     operator()(std::size_t   mode,
                                             const Source& real,
                                             const Source& imaginary) const
    {
        factors[mode] = {real, imaginary};
    }
};

template <class Kernel, class Executor>
struct ApplyStructureFactor
{
    const SplitComplexOperator<typename Kernel::source_type>* factors;
    StoreReciprocalMode<Kernel, Executor>                     finish;
    LIBEWALD_HOST_DEVICE void                                 operator()(std::size_t mode) const
    {
        finish(mode, factors[mode].real, factors[mode].imaginary);
    }
};

template <class Result>
LIBEWALD_HOST_DEVICE void add_reciprocal_mode(const SplitComplexOperator<Result>& mode,
                                              typename Result::value_type         cosine,
                                              typename Result::value_type         sine,
                                              typename Result::value_type*        value)
{
    for (std::size_t c = 0; c < Result::size; ++c)
        value[c] += mode.real.data()[c] * cosine - mode.imaginary.data()[c] * sine;
}

template <class Result, bool Add, class View>
LIBEWALD_HOST_DEVICE void store_reciprocal_projection(View                               result,
                                                      const typename Result::value_type* value,
                                                      typename Result::value_type inverse_volume)
{
    const auto offsets = logical_offsets<0, Result::rank>(result);
    for (std::size_t c = 0; c < Result::size; ++c)
    {
        if constexpr (Add)
            result.data()[offsets[c]] += inverse_volume * value[c];
        else
            result.data()[offsets[c]] = inverse_volume * value[c];
    }
}

// Each output row owns its complete field. There are no particle fields indexed
// by a worker ID, no scatter atomics, and no global reduction of worker slices.
template <class Result, class Positions, class Results, bool Add>
struct ReciprocalProjection
{
    using value_type = Result;
    using Real       = typename Result::value_type;
    const Tensor<Real, 3>*              wavevectors;
    const SplitComplexOperator<Result>* modes;
    Positions                           positions;
    Results                             results;
    Real                                inverse_volume;

    LIBEWALD_HOST_DEVICE void accumulate(std::size_t target,
                                         std::size_t mode,
                                         value_type& value) const
    {
        const Real phase  = reciprocal_phase(wavevectors[mode], positions[target]);
        const Real cosine = std::cos(phase), sine = std::sin(phase);
        add_reciprocal_mode(modes[mode], cosine, sine, value.data());
    }
    LIBEWALD_HOST_DEVICE void store(std::size_t target, const value_type& value) const
    {
        store_reciprocal_projection<Result, Add>(results[target], value.data(), inverse_volume);
    }
};

template <bool Add,
          class Kernel,
          class Positions,
          class Sources,
          class Results,
          SumExecutionPolicy Executor>
void evaluate_reciprocal(const Kernel&                                       kernel,
                         const typename Kernel::coordinate_type*             wavevectors,
                         std::size_t                                         mode_count,
                         Positions                                           positions,
                         Sources                                             sources,
                         Results                                             results,
                         SplitComplexOperator<typename Kernel::result_type>* modes,
                         kernel_scalar_t<Kernel>                             inverse_volume,
                         const Executor&                                     executor)
{
    if (positions.empty()) return;
    using Finish = StoreReciprocalMode<Kernel, Executor>;
    executor.reduce_sum(
        mode_count,
        positions.size(),
        StructureFactorReduction<typename Kernel::source_type, Positions, Sources, Finish>{
            wavevectors, positions, sources, Finish{kernel, wavevectors, modes}});
    executor.reduce_sum(positions.size(),
                        mode_count,
                        ReciprocalProjection<typename Kernel::result_type, Positions, Results, Add>{
                            wavevectors, modes, positions, results, inverse_volume});
}

}  // namespace detail

/**
 * @brief Prepared reciprocal operators for several related field channels.
 *
 * All channels share the cell, reciprocal cutoff, source type, structure
 * factor, and particle phases. Their result tensors may have different shapes.
 * This is useful when a field and its spatial derivative are needed together.
 */
template <detail::ReciprocalSpaceSummationKernel... Kernels>
    requires(sizeof...(Kernels) > 1)
class ReciprocalFieldPlan
{
    using kernel_tuple = std::tuple<Kernels...>;
    using first_kernel = std::tuple_element_t<0, kernel_tuple>;

    static_assert(
        (std::same_as<typename first_kernel::source_type, typename Kernels::source_type> && ...),
        "All reciprocal field channels must use the same source type");
    static_assert(
        (std::same_as<typename first_kernel::coordinate_type, typename Kernels::coordinate_type> &&
         ...),
        "All reciprocal field channels must use the same coordinate type");

   public:
    /// @brief Scalar precision common to the field channels.
    using scalar_type = detail::kernel_scalar_t<first_kernel>;
    /// @brief Cell geometry in the selected precision.
    using cell_type = PeriodicCell<scalar_type>;
    /** @brief Construct a plan with one kernel for each output channel. */
    ReciprocalFieldPlan(cell_type cell, scalar_type cutoff, Kernels... kernels)
        : cell_(cell),
          cutoff_(cutoff),
          kernels_(std::move(kernels)...),
          reciprocal_vectors_(reciprocal_space_vectors(cell_, cutoff_))
    {
    }

    /** @brief Rebuild reciprocal vectors after changing the periodic cell. */
    void update_cell(cell_type cell)
    {
        auto vectors        = reciprocal_space_vectors(cell, cutoff_);
        cell_               = std::move(cell);
        reciprocal_vectors_ = std::move(vectors);
    }

    /// @brief Return the periodic cell.
    [[nodiscard]] const cell_type& cell() const noexcept { return cell_; }
    /// @brief Return the reciprocal cutoff.
    [[nodiscard]] scalar_type cutoff() const noexcept { return cutoff_; }
    /// @brief Return the prepared nonzero reciprocal vectors.
    [[nodiscard]] const std::vector<typename cell_type::vector_type>& reciprocal_vectors()
        const noexcept
    {
        return reciprocal_vectors_;
    }

    /** @brief Return channel ``Index``'s analytical kernel. */
    template <std::size_t Index>
    [[nodiscard]] const auto& kernel() const noexcept
    {
        return std::get<Index>(kernels_);
    }

   private:
    cell_type                                    cell_;
    scalar_type                                  cutoff_;
    kernel_tuple                                 kernels_;
    std::vector<typename cell_type::vector_type> reciprocal_vectors_;
};

/** @brief Result views accepted by ``reciprocal_space_sum_into`` below. */
template <class... Kernels>
using ReciprocalFieldViews =
    std::tuple<detail::field_view_for_tensor_t<typename Kernels::result_type>...>;

/**
 * @brief Shared structure factors and per-channel reciprocal-mode storage.
 *
 * Capacity counts reciprocal vectors. Storage is independent of particle count
 * and CPU worker count; shared reduction tasks own their local accumulators.
 */
template <detail::ReciprocalSpaceSummationKernel... Kernels>
    requires(sizeof...(Kernels) > 1)
class ReciprocalFieldWorkspace
{
    using first_kernel = std::tuple_element_t<0, std::tuple<Kernels...>>;

   public:
    /// @brief Common source tensor of the field channels.
    using source_type = typename first_kernel::source_type;
    /** @brief Prepare shared factors and each channel's modes. */
    template <HostExecutionPolicy Executor>
    ReciprocalFieldWorkspace(std::size_t mode_capacity, const Executor& executor)
    {
        prepare(mode_capacity, executor);
    }
    /// @brief Grow shared factors and channel modes after changing the cell.
    template <HostExecutionPolicy Executor>
    void prepare(std::size_t mode_capacity, const Executor& executor)
    {
        std::apply([&](auto&... workspace) { (workspace.prepare(mode_capacity, executor), ...); },
                   modes_);
        if (mode_capacity > factors_.size()) factors_.resize(mode_capacity);
    }
    /// @brief Return whether an evaluation fits without allocation.
    [[nodiscard]] bool supports(std::size_t mode_count) const noexcept
    {
        return mode_count <= factors_.size() &&
               std::apply([mode_count](const auto&... workspace)
                          { return (workspace.supports(mode_count) && ...); },
                          modes_);
    }
    /// @brief Borrow shared split-complex structure factors.
    [[nodiscard]] auto* factors() noexcept { return factors_.data(); }
    /// @brief Borrow the mode workspace for one output channel.
    template <std::size_t Index>
    [[nodiscard]] auto& mode_workspace() noexcept
    {
        return std::get<Index>(modes_);
    }

   private:
    std::vector<SplitComplexOperator<source_type>> factors_;
    std::tuple<EwaldWorkspace<Kernels>...>         modes_;
};

namespace detail
{
// The host multi-channel path reduces all output components together so each
// particle/mode phase is evaluated once, without an N-by-K phase cache.
template <class Positions, class... Kernels>
struct MultiReciprocalProjection
{
    using Real       = kernel_scalar_t<std::tuple_element_t<0, std::tuple<Kernels...>>>;
    using value_type = Tensor<Real, (Kernels::result_type::size + ...)>;
    const Tensor<Real, 3>*                                                    wavevectors;
    std::tuple<const SplitComplexOperator<typename Kernels::result_type>*...> modes;
    Positions                                                                 positions;
    ReciprocalFieldViews<Kernels...>                                          results;
    Real                                                                      inverse_volume;

    void accumulate(std::size_t target, std::size_t mode, value_type& value) const
    {
        const Real  phase  = reciprocal_phase(wavevectors[mode], positions[target]);
        const Real  cosine = std::cos(phase), sine = std::sin(phase);
        std::size_t offset = 0;
        std::apply(
            [&](const auto*... channel_modes)
            {
                (
                    [&]
                    {
                        add_reciprocal_mode(
                            channel_modes[mode], cosine, sine, value.data() + offset);
                        offset += Kernels::result_type::size;
                    }(),
                    ...);
            },
            modes);
    }
    void store(std::size_t target, const value_type& value) const
    {
        std::size_t offset = 0;
        std::apply(
            [&](auto... channel_results)
            {
                (
                    [&]
                    {
                        store_reciprocal_projection<typename Kernels::result_type, true>(
                            channel_results[target], value.data() + offset, inverse_volume);
                        offset += Kernels::result_type::size;
                    }(),
                    ...);
            },
            results);
    }
};
}  // namespace detail

/**
 * @brief Add several reciprocal field channels, sharing the source reduction.
 *
 * Structure factors are computed once per wavevector. Each channel applies its
 * operator and projects its modes using the same reduction tasks as the single
 * channel CPU/CUDA path. The prepared workspace performs no per-call allocation.
 */
template <detail::ReciprocalSpaceSummationKernel... Kernels,
          detail::TensorFieldArgument PositionField,
          detail::TensorFieldArgument SourceField,
          HostExecutionPolicy         Executor>
    requires(sizeof...(Kernels) > 1 && SumExecutionPolicy<Executor> &&
             detail::field_matches_tensor<
                 PositionField,
                 typename std::tuple_element_t<0, std::tuple<Kernels...>>::coordinate_type>() &&
             detail::field_matches_tensor<
                 SourceField,
                 typename std::tuple_element_t<0, std::tuple<Kernels...>>::source_type>())
void reciprocal_space_sum_into(const ReciprocalFieldPlan<Kernels...>& plan,
                               const PositionField&                   positions,
                               const SourceField&                     sources,
                               ReciprocalFieldViews<Kernels...>       results,
                               ReciprocalFieldWorkspace<Kernels...>&  workspace,
                               const Executor&                        executor)
{
    using first_kernel = std::tuple_element_t<0, std::tuple<Kernels...>>;
    using source_type  = typename first_kernel::source_type;
    using Real         = detail::kernel_scalar_t<first_kernel>;
    const auto count   = positions.size();
    if (sources.size() != count ||
        !std::apply([count](const auto&... r) { return ((r.size() == count) && ...); }, results))
        throw std::invalid_argument("Position, source, and result counts must match");
    const auto modes = plan.reciprocal_vectors().size();
    if (!workspace.supports(modes))
        throw std::invalid_argument("Reciprocal field workspace has insufficient mode capacity");
    if (count == 0) return;
    const auto  p       = detail::borrow_field(positions);
    const auto  s       = detail::borrow_field(sources);
    const auto* vectors = plan.reciprocal_vectors().data();
    using Finish        = detail::StoreStructureFactor<source_type>;
    executor.reduce_sum(
        modes,
        count,
        detail::StructureFactorReduction<source_type, decltype(p), decltype(s), Finish>{
            vectors, p, s, Finish{workspace.factors()}});
    [&]<std::size_t... I>(std::index_sequence<I...>)
    {
        (
            [&]
            {
                using Kernel = std::tuple_element_t<I, std::tuple<Kernels...>>;
                auto* values = workspace.template mode_workspace<I>().modes();
                executor.for_each(
                    modes,
                    detail::ApplyStructureFactor<Kernel, Executor>{
                        workspace.factors(), {plan.template kernel<I>(), vectors, values}});
            }(),
            ...);
    }(std::index_sequence_for<Kernels...>{});
    const auto values = [&]<std::size_t... I>(std::index_sequence<I...>)
    {
        return std::tuple<const SplitComplexOperator<typename Kernels::result_type>*...>{
            workspace.template mode_workspace<I>().modes()...};
    }(std::index_sequence_for<Kernels...>{});
    executor.reduce_sum(count,
                        modes,
                        detail::MultiReciprocalProjection<decltype(p), Kernels...>{
                            vectors, values, p, results, Real{1} / plan.cell().volume()});
}
}  // namespace libewald
