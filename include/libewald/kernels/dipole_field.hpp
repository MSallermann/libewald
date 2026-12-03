#pragma once

/**
 * @file dipole_field.hpp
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
using DipoleFieldKernel = MultipoleKernel<1>;

/**
 * @brief Gaussian Ewald kernel for the Cartesian gradient of a dipole field.
 *
 * The result has two Cartesian indices: the field component and the
 * derivative direction.  It is the ``MultipoleKernel<1, 1>`` specialization.
 */
using DipoleFieldGradientKernel = MultipoleKernel<1, 1>;

}  // namespace libewald
