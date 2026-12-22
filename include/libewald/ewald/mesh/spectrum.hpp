#pragma once

/** @file ewald/mesh/spectrum.hpp
 * @brief Borrowed, unnormalized Fourier coefficients of assigned particle tensors.
 */
#include <libewald/core/periodic_cell.hpp>
#include <libewald/ewald/evaluation/config.hpp>
#include <libewald/ewald/mesh/fft.hpp>
#include <span>

namespace libewald::mesh
{
/** @brief Component-major forward FFT of a real assigned tensor field.
 * Storage remains owned by the producing workspace. A subsequent assignment,
 * workspace destruction, or cell update invalidates this borrow. Consumers must
 * use the same assignment policy and fractional grid. No volume, window,
 * multipole multiplicity, or FFT normalization is included in these coefficients.
 */
template <std::floating_point Real>
struct MeshSpectrum
{
    ComplexView<const Real> coefficients;
    PeriodicCell<Real>      cell;
    GridShape               grid;
    std::size_t             components;
    /// @brief Whether coefficients stores full or last-axis half spectra.
    FftTransform transform = FftTransform::complex;
    /// @brief Weight-differentiated spectra contain contracted channels, not raw moments.
    MeshDifferentiation differentiation = MeshDifferentiation::spectral;
    /// @brief Borrowed host metadata used only to validate reuse between differentiated plans.
    std::span<const Real> source_map_signature{};

    /// @brief Read a full-grid coefficient, reconstructing omitted conjugates without storage.
    [[nodiscard]] LIBEWALD_HOST_DEVICE Real real(std::size_t i) const
    {
        bool conjugate = false;
        return coefficients.real(stored_index(i, conjugate));
    }
    [[nodiscard]] LIBEWALD_HOST_DEVICE Real imaginary(std::size_t i) const
    {
        bool       conjugate = false;
        const auto index     = stored_index(i, conjugate);
        return (conjugate ? Real{-1} : Real{1}) * coefficients.imaginary(index);
    }

   private:
    LIBEWALD_HOST_DEVICE std::size_t stored_index(std::size_t i, bool& conjugate) const
    {
        if (transform == FftTransform::complex) return i;
        const auto points    = grid.x * grid.y * grid.z;
        const auto component = i / points;
        auto       x         = (i / (grid.y * grid.z)) % grid.x;
        auto       y         = (i / grid.z) % grid.y;
        auto       z         = i % grid.z;
        conjugate            = z > grid.z / 2;
        if (conjugate)
        {
            x = x == 0 ? 0 : grid.x - x;
            y = y == 0 ? 0 : grid.y - y;
            z = grid.z - z;
        }
        return ((component * grid.x + x) * grid.y + y) * (grid.z / 2 + 1) + z;
    }
};
}  // namespace libewald::mesh
// Preserve the established application-facing names.
namespace libewald
{
using mesh::MeshSpectrum;
}  // namespace libewald
