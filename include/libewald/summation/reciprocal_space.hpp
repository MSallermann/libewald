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
[[nodiscard]] auto apply_reciprocal_operator(const Kernel&   kernel,
                                             const Operator& tensor_operator,
                                             const Source&   structure_real,
                                             const Source&   structure_imaginary)
{
    using result_type = typename Kernel::result_type;
    return SplitComplexOperator<result_type>{
        .real      = contract_with_kernel(kernel, tensor_operator, structure_real),
        .imaginary = contract_with_kernel(kernel, tensor_operator, structure_imaginary),
    };
}

/** @brief Apply a split-complex reciprocal operator to a complex structure factor. */
template <class Kernel, SplitComplexOperatorType Operator, TensorArgument Source>
[[nodiscard]] auto apply_reciprocal_operator(const Kernel&   kernel,
                                             const Operator& tensor_operator,
                                             const Source&   structure_real,
                                             const Source&   structure_imaginary)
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
Real reciprocal_phase(const Tensor<Real, 3>& wavevector, const Position& position) noexcept
{
    Real phase = 0;
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        phase += wavevector(axis) * position(axis);
    }
    return phase;
}
}  // namespace detail

/**
 * @brief Evaluate the nonzero reciprocal-space Ewald contribution at every particle.
 * @tparam Kernel Analytical Ewald kernel with a real or split-complex reciprocal operator.
 * @tparam PositionField Owning field or field view matching the kernel coordinate type.
 * @tparam SourceField Owning field or field view matching the kernel source type.
 * @param cell Periodic simulation cell.
 * @param kernel Analytical kernel containing the Ewald splitting parameters.
 * @param positions Tensor field of Cartesian particle positions.
 * @param sources Tensor field of source values carried by the particles.
 * @param cutoff Positive finite spherical reciprocal-space cutoff.
 * @return Owning tensor field containing one accumulated result per particle.
 * @throws std::invalid_argument If the position and source counts differ or the
 * cutoff is not positive and finite.
 * @throws std::overflow_error If the reciprocal-vector search bounds cannot be
 * represented internally.
 *
 * For each nonzero reciprocal lattice vector, the function stores the real and
 * imaginary parts of the structure factor in separate real tensors:
 *
 * @f[
 *   S(\mathbf k) = \sum_j s_j e^{-i\mathbf k\cdot\mathbf r_j}
 *     = S_\mathrm{real}(\mathbf k) + i S_\mathrm{imag}(\mathbf k),
 * @f]
 *
 * where
 *
 * @f[
 *   S_\mathrm{real}(\mathbf k) =
 *     \sum_j s_j\cos(\mathbf k\cdot\mathbf r_j),\qquad
 *   S_\mathrm{imag}(\mathbf k) =
 *     -\sum_j s_j\sin(\mathbf k\cdot\mathbf r_j).
 * @f]
 *
 * Write the reciprocal operator as
 *
 * @f[
 *   \widetilde T_\mathrm{lr}(\mathbf k) = A(\mathbf k) + iB(\mathbf k).
 * @f]
 *
 * Applying it to the structure factor gives real and imaginary mode values
 *
 * @f[
 *   M_\mathrm{real} = A:S_\mathrm{real} - B:S_\mathrm{imag},\qquad
 *   M_\mathrm{imag} = A:S_\mathrm{imag} + B:S_\mathrm{real}.
 * @f]
 *
 * The returned field is the real part of the conventional complex expression
 *
 * @f[
 *   y_i^{\mathrm{reciprocal}}
 *   = \frac{1}{V}\operatorname{Re}\!\left[
 *       \sum_{\mathbf k\ne 0} e^{i\mathbf k\cdot\mathbf r_i}
 *       \widetilde T_\mathrm{lr}(\mathbf k) : S(\mathbf k)
 *     \right]
 *   = \frac{1}{V}\sum_{\mathbf k\ne 0}
 *       \left[M_\mathrm{real}(\mathbf k)\cos(\mathbf k\cdot\mathbf r_i)
 *       - M_\mathrm{imag}(\mathbf k)\sin(\mathbf k\cdot\mathbf r_i)\right].
 * @f]
 *
 * The split real representation avoids complex storage in the summation loop.
 * The reciprocal-vector generator supplies both members of every ``+k`` and
 * ``-k`` pair. The zero mode and self correction are separate contributions
 * and are not applied here. A finite zero mode still belongs in the complete
 * Ewald sum and is evaluated through ``zero_mode``.
 */
template <detail::ReciprocalSpaceSummationKernel Kernel,
          detail::TensorFieldArgument            PositionField,
          detail::TensorFieldArgument            SourceField>
    requires(detail::field_matches_tensor<PositionField, typename Kernel::coordinate_type>() &&
             detail::field_matches_tensor<SourceField, typename Kernel::source_type>())
[[nodiscard]] auto reciprocal_space_sum(const PeriodicCell<detail::kernel_scalar_t<Kernel>>& cell,
                                        const Kernel&                                        kernel,
                                        const PositionField&            positions,
                                        const SourceField&              sources,
                                        detail::kernel_scalar_t<Kernel> cutoff)
    -> detail::field_for_tensor_t<typename Kernel::result_type>
{
    detail::validate_cutoff(cutoff);
    if (positions.size() != sources.size())
    {
        throw std::invalid_argument("Position and source counts must match");
    }

    using scalar_type = detail::kernel_scalar_t<Kernel>;
    using source_type = typename Kernel::source_type;
    using result_type = typename Kernel::result_type;
    detail::field_for_tensor_t<result_type> results(positions.size());
    if (positions.empty())
    {
        return results;
    }

    // Field views may be strided, so map logical source components to their
    // storage offsets once and reuse the mapping for every particle.
    const auto source_offsets = detail::logical_offsets<0, source_type::rank>(sources[0]);
    std::vector<scalar_type> cosine_phases(positions.size());
    std::vector<scalar_type> sine_phases(positions.size());
    const scalar_type        inverse_volume = scalar_type{1} / cell.volume();

    for (const auto& wavevector : reciprocal_space_vectors(cell, cutoff))
    {
        source_type structure_real;
        source_type structure_imag;

        // Cache phases because each value is used once for the structure
        // factor and once again when evaluating its particle's result.
        for (std::size_t particle = 0; particle < positions.size(); ++particle)
        {
            const scalar_type phase = detail::reciprocal_phase(wavevector, positions[particle]);
            cosine_phases[particle] = std::cos(phase);
            sine_phases[particle]   = std::sin(phase);

            const auto source = sources[particle];
            for (std::size_t component = 0; component < source_type::size; ++component)
            {
                const auto source_value = source.data()[source_offsets[component]];
                structure_real.data()[component] += source_value * cosine_phases[particle];
                structure_imag.data()[component] -= source_value * sine_phases[particle];
            }
        }

        const auto tensor_operator = kernel.reciprocal_space(wavevector);
        const auto mode            = detail::apply_reciprocal_operator(
            kernel, tensor_operator, structure_real, structure_imag);
        for (std::size_t target = 0; target < positions.size(); ++target)
        {
            auto target_result = results[target];
            for (std::size_t component = 0; component < result_type::size; ++component)
            {
                target_result.data()[component] +=
                    inverse_volume * (mode.real.data()[component] * cosine_phases[target] -
                                      mode.imaginary.data()[component] * sine_phases[target]);
            }
        }
    }
    return results;
}

}  // namespace libewald

namespace libewald
{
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
 * @brief Reusable scratch storage for a multi-channel reciprocal evaluation.
 * @tparam Kernels Reciprocal field kernels in the associated plan.
 *
 * The phase arrays are private to each worker, avoiding synchronization while
 * allowing the structure factor and target evaluation to reuse the same phase
 * values. Each channel also owns worker-local partial result fields.
 */
template <detail::ReciprocalSpaceSummationKernel... Kernels>
    requires(sizeof...(Kernels) > 1)
class ReciprocalFieldWorkspace
{
    using workspace_tuple = std::tuple<EwaldWorkspace<Kernels>...>;
    using first_kernel    = std::tuple_element_t<0, std::tuple<Kernels...>>;

   public:
    /// @brief Scalar precision common to the field channels.
    using scalar_type = detail::kernel_scalar_t<std::tuple_element_t<0, std::tuple<Kernels...>>>;
    /// @brief Common source tensor type accepted by every channel.
    using source_type = typename first_kernel::source_type;

    /** @brief Prepare storage for the supplied particle and worker capacities. */
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    ReciprocalFieldWorkspace(std::size_t particle_capacity, std::size_t worker_capacity)
        : partials_(EwaldWorkspace<Kernels>(particle_capacity, worker_capacity)...),
          cosine_phases_(phase_storage_size(particle_capacity, worker_capacity)),
          sine_phases_(phase_storage_size(particle_capacity, worker_capacity)),
          particle_capacity_(particle_capacity),
          worker_capacity_(worker_capacity)
    {
        if (worker_capacity == 0)
        {
            throw std::invalid_argument("Reciprocal field workspace requires a worker");
        }
    }

    /// @brief Return whether an evaluation fits without allocation.
    [[nodiscard]] bool supports(std::size_t particle_count, std::size_t worker_count) const noexcept
    {
        return particle_count <= particle_capacity_ && worker_count <= worker_capacity_ &&
               std::apply([particle_count, worker_count](const auto&... workspace)
                          { return (workspace.supports(particle_count, worker_count) && ...); },
                          partials_);
    }

    /// @brief Borrow one channel's worker-local partial-result workspace.
    template <std::size_t Index>
    [[nodiscard]] auto& partial_workspace() noexcept
    {
        return std::get<Index>(partials_);
    }

    /// @brief Store one worker's cached phase for one particle.
    [[nodiscard]] scalar_type& cosine_phase(std::size_t worker, std::size_t particle) noexcept
    {
        return cosine_phases_[worker * particle_capacity_ + particle];
    }
    /// @brief Store one worker's cached phase for one particle.
    [[nodiscard]] scalar_type& sine_phase(std::size_t worker, std::size_t particle) noexcept
    {
        return sine_phases_[worker * particle_capacity_ + particle];
    }
    /// @brief Read one worker's cached cosine phase.
    [[nodiscard]] scalar_type cosine_phase(std::size_t worker, std::size_t particle) const noexcept
    {
        return cosine_phases_[worker * particle_capacity_ + particle];
    }
    /// @brief Read one worker's cached sine phase.
    [[nodiscard]] scalar_type sine_phase(std::size_t worker, std::size_t particle) const noexcept
    {
        return sine_phases_[worker * particle_capacity_ + particle];
    }

   private:
    [[nodiscard]] static std::size_t phase_storage_size(std::size_t particle_capacity,
                                                        std::size_t worker_capacity)
    {
        if (particle_capacity != 0 &&
            worker_capacity > std::numeric_limits<std::size_t>::max() / particle_capacity)
        {
            throw std::length_error("Reciprocal phase storage exceeds size_t");
        }
        return particle_capacity * worker_capacity;
    }

    workspace_tuple          partials_;
    std::vector<scalar_type> cosine_phases_;
    std::vector<scalar_type> sine_phases_;
    std::size_t              particle_capacity_ = 0;
    std::size_t              worker_capacity_   = 0;
};

/**
 * @brief Evaluate several reciprocal field channels while sharing Fourier work.
 *
 * The source structure factor and particle phases are computed once per mode.
 * Each channel then applies its own reciprocal operator to the shared structure
 * factor. The function performs no allocation when the workspace is prepared
 * for the requested particle and worker counts.
 */
template <detail::ReciprocalSpaceSummationKernel... Kernels,
          detail::TensorFieldArgument PositionField,
          detail::TensorFieldArgument SourceField,
          HostExecutionPolicy         Executor>
    requires(sizeof...(Kernels) > 1 &&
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
    using scalar_type = detail::kernel_scalar_t<std::tuple_element_t<0, std::tuple<Kernels...>>>;
    const std::size_t particle_count = positions.size();
    if (sources.size() != particle_count)
    {
        throw std::invalid_argument("Position and source counts must match");
    }
    const std::size_t worker_count = executor.concurrency();
    if (!workspace.supports(particle_count, worker_count))
    {
        throw std::invalid_argument("Reciprocal field workspace is too small");
    }
    const bool result_counts_match = [&]<std::size_t... Index>(std::index_sequence<Index...>)
    {
        return ((std::get<Index>(results).size() == particle_count) && ...);
    }(std::index_sequence_for<Kernels...>{});
    if (!result_counts_match)
    {
        throw std::invalid_argument("Position, source, and result counts must match");
    }
    if (particle_count == 0)
    {
        return;
    }

    using source_type = typename std::tuple_element_t<0, std::tuple<Kernels...>>::source_type;
    const auto source_offsets = detail::logical_offsets<0, source_type::rank>(sources[0]);
    const auto result_offsets = [&]<std::size_t... Index>(std::index_sequence<Index...>)
    {
        return std::tuple{
            detail::logical_offsets<0, Kernels::result_type::rank>(std::get<Index>(results)[0])...};
    }(std::index_sequence_for<Kernels...>{});
    const auto partial_offsets = [&]<std::size_t... Index>(std::index_sequence<Index...>)
    {
        return std::tuple{detail::logical_offsets<0, Kernels::result_type::rank>(
            workspace.template partial_workspace<Index>().partial_result(0, 0))...};
    }(std::index_sequence_for<Kernels...>{});

    // Clear every channel's worker-local accumulation fields.
    executor.for_each_worker(
        worker_count * particle_count,
        [&](std::size_t index, std::size_t worker)
        {
            static_cast<void>(worker);
            const std::size_t partial_worker = index / particle_count;
            const std::size_t particle       = index % particle_count;
            [&]<std::size_t... Index>(std::index_sequence<Index...>)
            {
                (
                    [&]
                    {
                        auto partial = workspace.template partial_workspace<Index>().partial_result(
                            partial_worker, particle);
                        for (std::size_t component = 0; component < Kernels::result_type::size;
                             ++component)
                        {
                            partial.data()[std::get<Index>(partial_offsets)[component]] = 0.0;
                        }
                    }(),
                    ...);
            }(std::index_sequence_for<Kernels...>{});
        });

    const scalar_type inverse_volume = scalar_type{1} / plan.cell().volume();
    executor.for_each_worker(
        plan.reciprocal_vectors().size(),
        [&](std::size_t wavevector_index, std::size_t worker)
        {
            const auto& wavevector = plan.reciprocal_vectors()[wavevector_index];
            source_type structure_real;
            source_type structure_imaginary;

            for (std::size_t particle = 0; particle < particle_count; ++particle)
            {
                const scalar_type phase = detail::reciprocal_phase(wavevector, positions[particle]);
                const scalar_type cosine_phase           = std::cos(phase);
                const scalar_type sine_phase             = std::sin(phase);
                workspace.cosine_phase(worker, particle) = cosine_phase;
                workspace.sine_phase(worker, particle)   = sine_phase;
                const auto source                        = sources[particle];
                for (std::size_t component = 0; component < source_type::size; ++component)
                {
                    const scalar_type source_value = source.data()[source_offsets[component]];
                    structure_real.data()[component] += source_value * cosine_phase;
                    structure_imaginary.data()[component] -= source_value * sine_phase;
                }
            }

            [&]<std::size_t... Index>(std::index_sequence<Index...>)
            {
                (
                    [&]
                    {
                        const auto mode = detail::apply_reciprocal_operator(
                            plan.template kernel<Index>(),
                            plan.template kernel<Index>().reciprocal_space(wavevector),
                            structure_real,
                            structure_imaginary);
                        for (std::size_t target = 0; target < particle_count; ++target)
                        {
                            auto partial =
                                workspace.template partial_workspace<Index>().partial_result(
                                    worker, target);
                            const scalar_type cosine_phase = workspace.cosine_phase(worker, target);
                            const scalar_type sine_phase   = workspace.sine_phase(worker, target);
                            for (std::size_t component = 0; component < Kernels::result_type::size;
                                 ++component)
                            {
                                partial.data()[std::get<Index>(partial_offsets)[component]] +=
                                    inverse_volume *
                                    (mode.real.data()[component] * cosine_phase -
                                     mode.imaginary.data()[component] * sine_phase);
                            }
                        }
                    }(),
                    ...);
            }(std::index_sequence_for<Kernels...>{});
        });

    executor.for_each_worker(
        particle_count,
        [&](std::size_t particle, std::size_t worker)
        {
            static_cast<void>(worker);
            [&]<std::size_t... Index>(std::index_sequence<Index...>)
            {
                (
                    [&]
                    {
                        auto result = std::get<Index>(results)[particle];
                        for (std::size_t partial_worker = 0; partial_worker < worker_count;
                             ++partial_worker)
                        {
                            const auto partial =
                                workspace.template partial_workspace<Index>().partial_result(
                                    partial_worker, particle);
                            for (std::size_t component = 0; component < Kernels::result_type::size;
                                 ++component)
                            {
                                result.data()[std::get<Index>(result_offsets)[component]] +=
                                    partial.data()[std::get<Index>(partial_offsets)[component]];
                            }
                        }
                    }(),
                    ...);
            }(std::index_sequence_for<Kernels...>{});
        });
}

}  // namespace libewald
