#pragma once

/** @file ewald/mesh/parameters.hpp
 * @brief Mesh sizing and reciprocal-mode preparation for the prepared PME path.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <libewald/core/lattice_vectors.hpp>
#include <libewald/core/periodic_cell.hpp>
#include <libewald/ewald/mesh/fft.hpp>
#include <libewald/ewald/mesh/grid.hpp>
#include <libewald/ewald/mesh/interpolation.hpp>
#include <libewald/ewald/mesh/prepare.hpp>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace libewald::mesh
{
/**
 * @brief Return the smallest Nyquist-safe mesh for a reciprocal cutoff.
 * @param cell Periodic simulation cell.
 * @param reciprocal_space_cutoff Positive reciprocal-space cutoff.
 * @return Mesh extents that can represent every retained reciprocal mode
 *         without aliasing.
 * @throws std::invalid_argument If the cutoff is not positive and finite.
 * @throws std::length_error If a required mesh extent cannot be represented.
 */
template <std::floating_point Real>
[[nodiscard]] inline GridShape minimum_particle_mesh_grid(
    const PeriodicCell<Real>& cell, std::type_identity_t<Real> reciprocal_space_cutoff)
{
    libewald::detail::validate_cutoff(reciprocal_space_cutoff);
    GridShape result{};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const auto& lattice = cell.lattice();
        const Real  lattice_vector_norm =
            std::hypot(lattice(0, axis), lattice(1, axis), lattice(2, axis));
        const auto required_frequency = libewald::detail::checked_floor(
            lattice_vector_norm * reciprocal_space_cutoff / (Real{2} * std::numbers::pi_v<Real>));
        const auto maximum_extent = std::numeric_limits<std::size_t>::max();
        if (required_frequency < 0 || static_cast<std::uintmax_t>(required_frequency) >
                                          (static_cast<std::uintmax_t>(maximum_extent) - 1U) / 2U)
            throw std::length_error("Required FFT grid extent exceeds size_t");
        const std::size_t extent         = 2U * static_cast<std::size_t>(required_frequency) + 1U;
        const std::size_t minimum_extent = 2U;
        if (axis == 0)
            result.x = std::max(extent, minimum_extent);
        else if (axis == 1)
            result.y = std::max(extent, minimum_extent);
        else
            result.z = std::max(extent, minimum_extent);
    }
    return result;
}

template <std::floating_point Real>
inline void validate_grid_covers_cutoff(const PeriodicCell<Real>&  cell,
                                        const GridShape&           shape,
                                        std::type_identity_t<Real> cutoff)
{
    const auto minimum_grid = minimum_particle_mesh_grid(cell, cutoff);
    for (std::size_t axis = 0; axis < 3; ++axis)
        if (grid_extent(shape, axis) < grid_extent(minimum_grid, axis))
            throw std::invalid_argument("FFT grid is too small for the reciprocal cutoff");
}

/** @brief Executor task for cell-independent interpolation corrections. */
template <class Real, class Executor, class Interpolation>
struct PrepareMeshWindow
{
    GridShape                                                                       grid, stored;
    typename libewald::execution::Memory<Executor>::template Capture<Interpolation> interpolation;
    Real*                                                                           corrections;

    LIBEWALD_HOST_DEVICE void operator()(std::size_t index) const
    {
        const auto frequency = grid_frequency(
            grid, index / (stored.y * stored.z), (index / stored.z) % stored.y, index % stored.z);
        const Real window     = interpolation.fourier_window(frequency, grid);
        const Real correction = Real{1} / (window * window);
        corrections[index] =
            std::isfinite(window) && std::isfinite(correction) && correction > Real{0} ? correction
                                                                                       : Real{-1};
    }
};

/** @brief Immutable window storage, reusable only with the same grid and interpolation. */
template <class Real, class Executor>
struct MeshWindow
{
    typename libewald::execution::Memory<Executor>::template Buffer<Real> corrections;
    FftTransform                                                          transform;

    template <class Interpolation>
    MeshWindow(GridShape            grid,
               const Interpolation& interpolation,
               const Executor&      executor,
               FftTransform         kind = FftTransform::complex)
        : corrections(libewald::execution::Memory<Executor>::template allocate<Real>(
              spectral_grid(grid, kind).point_count(), executor)),
          transform(kind)
    {
        prepare_modes(corrections.size(),
                      executor,
                      PrepareMeshWindow<Real, Executor, Interpolation>{
                          grid, spectral_grid(grid, kind), interpolation, corrections.data()});
    }
};

/** @brief Select active modes and recompute wavevectors on the execution device. */
template <class Real>
struct SelectMeshModes
{
    GridShape          grid, stored;
    Tensor<Real, 3, 3> reciprocal;
    Real               cutoff_squared;
    const Real*        window;
    Real*              corrections;
    Tensor<Real, 3>*   wavevectors;

    LIBEWALD_HOST_DEVICE void operator()(std::size_t index) const
    {
        const auto frequency = grid_frequency(
            grid, index / (stored.y * stored.z), (index / stored.z) % stored.y, index % stored.z);
        if (frequency.x == 0 && frequency.y == 0 && frequency.z == 0) return;
        const auto wavevector = libewald::detail::integer_combination(
            reciprocal, frequency.x, frequency.y, frequency.z);
        if (libewald::detail::squared_norm(wavevector) > cutoff_squared) return;
        corrections[index] = window[index];
        wavevectors[index] = wavevector;
    }
};

/** @brief Materialize preparation metadata for deterministic host compaction. */
template <class Value, class Executor>
std::vector<Value> mesh_metadata(
    typename libewald::execution::Memory<Executor>::template Buffer<Value>&& buffer,
    const Executor&                                                          executor)
{
    if constexpr (HostExecutionPolicy<Executor>)
        return std::move(buffer);
    else
    {
        typename libewald::execution::Memory<Executor>::template HostBuffer<Value> host(
            buffer.size());
        buffer.download_async({host.data(), host.size()}, executor);
        executor.synchronize();
        return std::vector<Value>(host.data(), host.data() + host.size());
    }
}

/** @brief Prepare modes on the executor, then visit active metadata in grid order on the host. */
template <class Real, class Executor, class Visitor>
std::vector<Real> prepare_mesh_modes(const PeriodicCell<Real>&         cell,
                                     GridShape                         grid,
                                     Real                              cutoff,
                                     const MeshWindow<Real, Executor>& window,
                                     const Executor&                   executor,
                                     Visitor                           visitor)
{
    validate_grid_covers_cutoff(cell, grid, cutoff);
    using Memory = libewald::execution::Memory<Executor>;
    Memory::validate(window.corrections, executor);
    const auto stored             = spectral_grid(grid, window.transform);
    const auto count              = stored.point_count();
    auto       device_corrections = Memory::template allocate<Real>(count, executor);
    auto       device_wavevectors = Memory::template allocate<Tensor<Real, 3>>(count, executor);
    prepare_modes(count,
                  executor,
                  SelectMeshModes<Real>{grid,
                                        stored,
                                        cell.reciprocal_lattice(),
                                        cutoff * cutoff,
                                        window.corrections.data(),
                                        device_corrections.data(),
                                        device_wavevectors.data()});
    auto corrections = mesh_metadata<Real>(std::move(device_corrections), executor);
    auto wavevectors = mesh_metadata<Tensor<Real, 3>>(std::move(device_wavevectors), executor);
    for (std::size_t index = 0; index < corrections.size(); ++index)
    {
        if (corrections[index] < Real{0})
            throw std::invalid_argument(
                "Mesh interpolation window is not invertible at an active mode");
        if (corrections[index] != Real{0}) visitor(index, wavevectors[index]);
    }
    return corrections;
}

}  // namespace libewald::mesh
// Preserve the established application-facing names.
namespace libewald
{
using mesh::minimum_particle_mesh_grid;
}  // namespace libewald
