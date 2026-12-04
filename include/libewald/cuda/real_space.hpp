#pragma once

/** @file real_space.hpp
 * @brief Prepared CUDA all-pairs evaluation of the real-space Ewald contribution.
 */

#include <libewald/backends/cuda.hpp>
#include <libewald/summation/real_space.hpp>

namespace libewald
{
namespace detail
{
// Capture only device pointers and small numerical values, never host owners.
template <class Kernel, class Positions, class Sources, class Results>
struct CudaRealSpaceTarget
{
    using Real = kernel_scalar_t<Kernel>;
    PeriodicCell<Real>     cell;
    Kernel                 kernel;
    Real                   cutoff;
    const Tensor<Real, 3>* translations;
    std::size_t            translation_count;
    Positions              positions;
    Sources                sources;
    Results                results;

    LIBEWALD_HOST_DEVICE void operator()(std::size_t target) const
    {
        typename Kernel::result_type total;
        for (std::size_t source = 0; source < sources.size(); ++source)
        {
            Tensor<Real, 3> displacement;
            for (std::size_t axis = 0; axis < 3; ++axis)
                displacement(axis) = positions(target, axis) - positions(source, axis);
            const auto centered = centered_displacement(cell, displacement);
            for (std::size_t image = 0; image < translation_count; ++image)
            {
                auto vector = centered;
                for (std::size_t axis = 0; axis < 3; ++axis)
                    vector(axis) += translations[image](axis);
                // Only the central self image is excluded; other self images contribute.
                if (target == source && vector(0) == Real{0} && vector(1) == Real{0} &&
                    vector(2) == Real{0})
                    continue;
                // Two-argument hypot is device callable and avoids squared-norm overflow.
                if (std::hypot(std::hypot(vector(0), vector(1)), vector(2)) > cutoff) continue;
                const auto value =
                    contract_with_kernel(kernel, kernel.real_space(vector), sources[source]);
                for (std::size_t component = 0; component < Kernel::result_type::size; ++component)
                    total.data()[component] += value.data()[component];
            }
        }
        // A single thread owns this target, including all of its strided components.
        auto       output  = results[target];
        const auto offsets = logical_offsets<0, Kernel::result_type::rank>(output);
        for (std::size_t component = 0; component < Kernel::result_type::size; ++component)
            output.data()[offsets[component]] = total.data()[component];
    }
};
}  // namespace detail

/**
 * @brief Reusable CUDA plan for the real-space contribution only.
 * @tparam Kernel Ewald kernel whose real_space and optional contract functions
 * are device callable. Kernel copies must contain no host-only pointers.
 *
 * Geometry and translation candidates are prepared on the host and uploaded
 * once. evaluate_into enqueues all-pairs traversal without allocations or host
 * transfers. It overwrites the output and includes periodic self images, but
 * excludes the central self interaction. Reciprocal, self-correction, and zero
 * modes are not evaluated by this plan.
 *
 * Input/output views must reference memory accessible on the current CUDA device.
 * Output components must not alias each other or any input. Inputs must be finite;
 * distinct particles must not coincide modulo the lattice for singular kernels.
 * Keep buffers, plan, and borrowed stream alive until evaluation completes.
 */
template <detail::RealSpaceSummationKernel Kernel>
class CudaRealSpacePlan
{
    static_assert(std::is_trivially_copyable_v<Kernel>, "CUDA kernels must be trivially copyable");

   public:
    /// Precision selected by the kernel.
    using scalar_type = detail::kernel_scalar_t<Kernel>;
    /// Host geometry used to prepare the translation cache.
    using cell_type = PeriodicCell<scalar_type>;

    /** @brief Prepare a translation cache and upload it using the borrowed executor.
     * @param cell Periodic simulation geometry, in the kernel's precision.
     * @param kernel Device-callable analytical kernel, copied into the plan.
     * @param cutoff Positive finite spherical real-space cutoff.
     * @param executor Borrowed stream used for preparation and subsequent evaluation.
     */
    CudaRealSpacePlan(cell_type cell, Kernel kernel, scalar_type cutoff, CudaExecutor executor)
        : cell_(cell), kernel_(kernel), cutoff_(cutoff), executor_(executor)
    {
        update_cell(cell);
    }

    /** @brief Wait for queued work, then rebuild and upload translations for a new cell.
     * @param cell Replacement periodic simulation geometry.
     *
     * Particle buffers remain valid; the caller updates their positions separately.
     * This preparation step may allocate. A failed rebuild leaves the plan unchanged.
     */
    void update_cell(cell_type cell)
    {
        executor_.synchronize();
        const auto translations = real_space_lattice_translations(cell, cutoff_);
        CudaBuffer<typename cell_type::vector_type> uploaded(translations.size());
        uploaded.upload(translations, executor_);
        translations_ = std::move(uploaded);
        cell_         = cell;
    }

#if defined(__CUDACC__) || defined(DOXYGEN)
    /** @brief Enqueue the real-space field into a caller-owned device field.
     * @param positions Cartesian particle positions, possibly unwrapped and strided.
     * @param sources Source tensors with matching particle count and precision.
     * @param results Writable result view, with disjoint storage and matching count.
     * @throws std::invalid_argument If the field sizes differ.
     * @note No synchronization takes place; wait on the executor before host access.
     */
    template <class Position,
              class Source,
              class Result,
              std::size_t... SourceAxes,
              std::size_t... ResultAxes>
        requires(detail::field_matches_tensor<TensorFieldView<Position, 3>,
                                              typename Kernel::coordinate_type>() &&
                 detail::field_matches_tensor<TensorFieldView<Source, SourceAxes...>,
                                              typename Kernel::source_type>() &&
                 detail::field_matches_tensor<TensorFieldView<Result, ResultAxes...>,
                                              typename Kernel::result_type>() &&
                 !std::is_const_v<Result>)
    void evaluate_into(TensorFieldView<Position, 3>           positions,
                       TensorFieldView<Source, SourceAxes...> sources,
                       TensorFieldView<Result, ResultAxes...> results) const
    {
        if (positions.size() != sources.size() || positions.size() != results.size())
            throw std::invalid_argument("CUDA position, source, and result counts must match");
        using Task = detail::
            CudaRealSpaceTarget<Kernel, decltype(positions), decltype(sources), decltype(results)>;
        const Task task{cell_,
                        kernel_,
                        cutoff_,
                        translations_.data(),
                        translations_.size(),
                        positions,
                        sources,
                        results};
        executor_.for_each(positions.size(), task);
    }
#endif

   private:
    cell_type                                   cell_;
    Kernel                                      kernel_;
    scalar_type                                 cutoff_;
    CudaExecutor                                executor_;
    CudaBuffer<typename cell_type::vector_type> translations_;
};
}  // namespace libewald
