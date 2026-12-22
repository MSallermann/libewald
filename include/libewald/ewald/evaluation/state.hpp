#pragma once
/** @file ewald/evaluation/state.hpp
 * @brief Cell-dependent preparation shared by plans and reciprocal accumulators.
 */
#include <libewald/ewald/evaluation/dispatch.hpp>
namespace libewald::evaluation
{
enum class PreparationMode
{
    direct,
    mesh,
    factored_potential,
    potential_expansion
};
struct PreparationOptions
{
    PreparationMode     mode            = PreparationMode::direct;
    FftTransform        transform       = FftTransform::complex;
    MeshDifferentiation differentiation = MeshDifferentiation::spectral;
};

template <class Real, class Executor, class Interpolation>
struct PreparedState
{
    using Interface = KernelInterface<Real, Executor, Interpolation>;
    Geometry<Real, Executor, Interpolation> geometry;
    std::vector<std::unique_ptr<Interface>> kernels;
    std::vector<Real>                       source_map_signature;

    PreparedState(PeriodicCell<Real>                                                cell,
                  EwaldCutoffs<Real>                                                cutoffs,
                  GridShape                                                         grid,
                  Interpolation                                                     interpolation,
                  const auto&                                                       prototypes,
                  const Executor&                                                   e,
                  PreparationOptions                                                options = {},
                  std::shared_ptr<const libewald::mesh::MeshWindow<Real, Executor>> window  = {})
        : geometry(cell,
                   cutoffs,
                   grid,
                   interpolation,
                   options.mode != PreparationMode::direct,
                   e,
                   std::move(window),
                   options.transform,
                   options.differentiation)
    {
        for (const auto& kernel : prototypes)
        {
            switch (options.mode)
            {
                case PreparationMode::direct:
                case PreparationMode::mesh:
                    kernels.push_back(
                        kernel->prepare(geometry, options.mode == PreparationMode::mesh, e));
                    break;
                case PreparationMode::factored_potential:
                case PreparationMode::potential_expansion:
                    kernels.push_back(kernel->prepare_factored(
                        geometry, options.mode == PreparationMode::potential_expansion, e));
                    break;
            }
        }
        if (options.differentiation == MeshDifferentiation::mesh_weights)
            source_map_signature = prototypes.front()->mesh_map_signature(true);
        geometry.release_host();
    }
    void validate(const Executor& e) const
    {
        geometry.validate(e);
        for (const auto& kernel : kernels) kernel->validate(e);
    }
};
}  // namespace libewald::evaluation
