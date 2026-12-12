#pragma once

/** @file ewald/mesh/spectrum.hpp
 * @brief Borrowed, unnormalized Fourier coefficients of assigned particle tensors.
 */
#include <libewald/core/periodic_cell.hpp>
#include <libewald/ewald/mesh/fft.hpp>

namespace libewald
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
};
}  // namespace libewald
