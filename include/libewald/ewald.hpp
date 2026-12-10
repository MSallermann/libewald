#pragma once

/** @file ewald.hpp
 * @brief Complete public C++ API umbrella.
 *
 * Include ``core.hpp`` or ``ewald/evaluation.hpp`` when a narrower dependency
 * boundary is preferable. Validation-only convergence utilities are available
 * separately from ``ewald/convergence.hpp``.
 */

#include <libewald/core.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/ewald/evaluation/config.hpp>
#include <libewald/ewald/mesh/fft.hpp>
#include <libewald/ewald/mesh/grid.hpp>
#include <libewald/ewald/mesh/interpolation.hpp>
#include <libewald/ewald/mesh/parameters.hpp>
#include <libewald/ewald/spatial_derivatives.hpp>
#include <libewald/ewald/strain.hpp>
#include <libewald/kernels/cartesian_multipole.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <libewald/kernels/multipole_conversion.hpp>
#include <libewald/kernels/multipole_observables.hpp>
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <libewald/kernels/yukawa.hpp>
#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
#endif
