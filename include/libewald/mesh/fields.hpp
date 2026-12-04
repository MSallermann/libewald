#pragma once
/** @file fields.hpp
 * @brief Multiple PME field channels sharing assignment and Fourier transforms.
 */
#include <libewald/direct.hpp>
#include <libewald/mesh/reciprocal.hpp>

namespace libewald
{
/** @brief Prepared channels sharing one forward and one batched inverse FFT.
 * Every kernel must use the same source tensor and coordinate type. Result
 * shapes and analytical operators may differ, including spatial and strain
 * derivatives. The executor selects host or device storage; it is never retained.
 */
template <FftBackend        Backend,
          MeshInterpolation Interpolation,
          ExecutionPolicy   Executor,
          detail::ReciprocalSpaceSummationKernel... Kernels>
    requires(sizeof...(Kernels) > 1)
class ParticleMeshFieldPlan
    : public detail::MeshPlanData<Backend, Interpolation, Executor, Kernels...>
{
    using Base = detail::MeshPlanData<Backend, Interpolation, Executor, Kernels...>;

   public:
    using Base::Base;
    /// @brief Borrow the analytical kernel for channel I.
    template <std::size_t I>
    [[nodiscard]] const auto& kernel() const noexcept
    {
        return Base::template channel_kernel<I>();
    }
};
/// @brief Infer backend, interpolation, executor and kernel channel types.
template <class Real, class B, class I, class E, class... K>
ParticleMeshFieldPlan(PeriodicCell<Real>, ParticleMeshParameters<Real>, B, I, const E&, K...)
    -> ParticleMeshFieldPlan<B, I, E, K...>;

/** @brief Reusable mesh storage and caller-owned FFT scratch for all channels. */
template <FftBackend        Backend,
          MeshInterpolation Interpolation,
          ExecutionPolicy   Executor,
          detail::ReciprocalSpaceSummationKernel... Kernels>
    requires(sizeof...(Kernels) > 1)
class ParticleMeshFieldWorkspace
    : public detail::MeshWorkspace<
          ParticleMeshFieldPlan<Backend, Interpolation, Executor, Kernels...>>
{
    using Base =
        detail::MeshWorkspace<ParticleMeshFieldPlan<Backend, Interpolation, Executor, Kernels...>>;

   public:
    using Base::Base;
};
/// @brief Infer workspace types from the prepared channel plan.
template <class B, class I, class E, class... K>
ParticleMeshFieldWorkspace(const ParticleMeshFieldPlan<B, I, E, K...>&, const E&)
    -> ParticleMeshFieldWorkspace<B, I, E, K...>;

/** @brief Overwrite multiple reciprocal fields with shared assignment and FFTs.
 * Field sizes and plan/workspace devices are checked before submitting work. CUDA callers pass
 * device views and keep plan, workspace and fields alive until completion.
 */
// clang-format off
template <FftBackend Backend, MeshInterpolation Interpolation, ExecutionPolicy Executor,
          detail::ReciprocalSpaceSummationKernel... Kernels,
          detail::TensorFieldArgument Positions, detail::TensorFieldArgument Sources>
    requires(sizeof...(Kernels)>1 &&
        detail::field_matches_tensor<Positions, typename std::tuple_element_t<0,std::tuple<Kernels...>>::coordinate_type>() &&
        detail::field_matches_tensor<Sources, typename std::tuple_element_t<0,std::tuple<Kernels...>>::source_type>())
void particle_mesh_reciprocal_field_sum_into(
    const ParticleMeshFieldPlan<Backend, Interpolation, Executor, Kernels...>& plan,
    const Positions& positions, const Sources& sources,
    std::tuple<detail::field_view_for_tensor_t<typename Kernels::result_type>...> results,
    ParticleMeshFieldWorkspace<Backend, Interpolation, Executor, Kernels...>& workspace,
    const Executor& executor)
// clang-format on
{
    const bool matching = std::apply(
        [&](const auto&... field) { return ((field.size() == positions.size()) && ...); }, results);
    if (!matching || positions.size() != sources.size())
        throw std::invalid_argument("Position, source, and result counts must match");
    plan.validate(executor);
    workspace.validate(plan, executor);
    detail::mesh_reciprocal(plan, positions, sources, results, workspace, executor);
}

/** @brief Evaluate complete PME fields with a shared reciprocal pipeline.
 * Each channel then applies its own real-space, self and zero-mode operators.
 * Zero-mode contexts remain explicit host data; evaluation is asynchronous on
 * CUDA and performs no allocation. Results must not alias each other or inputs.
 */
// clang-format off
template <FftBackend Backend, MeshInterpolation Interpolation, ExecutionPolicy Executor,
          detail::EwaldSummationKernel... Kernels,
          detail::TensorFieldArgument Positions, detail::TensorFieldArgument Sources,
          class Contexts, RealSpaceNeighborList Neighbors>
    requires(sizeof...(Kernels)>1 &&
        detail::field_matches_tensor<Positions, typename std::tuple_element_t<0,std::tuple<Kernels...>>::coordinate_type>() &&
        detail::field_matches_tensor<Sources, typename std::tuple_element_t<0,std::tuple<Kernels...>>::source_type>())
void evaluate_into(const ParticleMeshFieldPlan<Backend, Interpolation, Executor, Kernels...>& plan,
    const Positions& positions, const Sources& sources,
    std::tuple<detail::field_view_for_tensor_t<typename Kernels::result_type>...> results,
    const Contexts& contexts, ParticleMeshFieldWorkspace<Backend, Interpolation, Executor, Kernels...>& workspace,
    const Neighbors& neighbors, const Executor& executor)
// clang-format on
{
    if (neighbors.particle_count() != positions.size())
        throw std::invalid_argument("Neighbor-list and field particle counts must match");
    particle_mesh_reciprocal_field_sum_into(plan, positions, sources, results, workspace, executor);
    [&]<std::size_t... I>(std::index_sequence<I...>)
    {
        (
            [&]
            {
                detail::accumulate_real_space(plan.cell(),
                                              plan.template kernel<I>(),
                                              plan.real_space_cutoff(),
                                              plan.real_space_translations(),
                                              positions,
                                              sources,
                                              neighbors,
                                              std::get<I>(results),
                                              executor);
                detail::accumulate_self_and_zero(plan.template kernel<I>(),
                                                 sources,
                                                 std::get<I>(results),
                                                 std::get<I>(contexts),
                                                 executor);
            }(),
            ...);
    }(std::index_sequence_for<Kernels...>{});
}
}  // namespace libewald
