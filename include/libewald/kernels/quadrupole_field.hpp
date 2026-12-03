#pragma once

/**
 * @file quadrupole_field.hpp
 * @brief Named alias for the Cartesian quadrupole field-gradient kernel.
 */

#include <libewald/kernels/multipole.hpp>

namespace libewald
{
/**
 * @brief Gaussian Ewald kernel for the field gradient of Cartesian quadrupoles.
 *
 * The alias uses ``MultipoleKernel<2, 1>`` with the raw-derivative convention:
 * its rank-four operator is ``+d_i d_j d_k d_l (1/r)`` and contracts the last
 * two axes with a Cartesian quadrupole source.
 */
using QuadrupoleFieldGradientKernel =
    MultipoleKernel<2, 1, MultipoleKernelConvention::raw_derivative>;

}  // namespace libewald
