#pragma once

/** @file ewald.hpp
 * @brief Convenience entry point for prepared C++ evaluation and built-in kernels.
 *
 * Start with examples/prepared_plan.cpp for a complete calculation. The workflow
 * is: describe cell and particle fields, choose kernels and an executor, construct
 * a PreparedPlan, allocate its Workspace, and reuse evaluate_into().
 *
 * ewald/evaluation.hpp is the focused evaluation entry point; core.hpp collects
 * tensor and geometry building blocks. This umbrella includes FFTW when enabled.
 * CUDA/HIP execution and FFT backends, reciprocal strain, and convergence helpers
 * have separate headers. See include/README.md for the header reading order and
 * include/libewald/README.md for the numerical implementation walkthrough.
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
#include <libewald/kernels/symmetric_multipole.hpp>
#include <libewald/kernels/tesseral_multipole.hpp>
#include <libewald/kernels/yukawa.hpp>
#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
#endif
