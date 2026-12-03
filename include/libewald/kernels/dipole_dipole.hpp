#pragma once

/**
 * @file dipole_dipole.hpp
 * @brief Named alias for the point-dipole Ewald kernel.
 */

#include <libewald/kernels/multipole.hpp>

namespace libewald
{
/**
 * @brief Gaussian Ewald kernel for point dipoles.
 *
 * This is the ``MultipoleKernel<1>`` specialization: a rank-one source is
 * contracted with the last operator axis to produce a vector electric field.
 */
using DipoleDipoleKernel = MultipoleKernel<1>;

}  // namespace libewald
