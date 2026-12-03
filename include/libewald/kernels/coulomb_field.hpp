#pragma once

/**
 * @file coulomb_field.hpp
 * @brief Named aliases for scalar-charge Coulomb field kernels.
 */

#include <cstddef>
#include <libewald/kernels/multipole.hpp>

namespace libewald
{
/**
 * @brief Gaussian Ewald kernel for a scalar-charge Coulomb field derivative.
 * @tparam DerivativeOrder Number of spatial derivatives applied to the field.
 *
 * The implementation is the ``MultipoleKernel<0, DerivativeOrder>``
 * specialization. This alias keeps the physical scalar-charge API explicit
 * while sharing the derivative implementation with point multipoles.
 */
template <std::size_t DerivativeOrder>
using CoulombFieldKernel = MultipoleKernel<0, DerivativeOrder>;

/// @brief Order-zero scalar-charge Coulomb field kernel.
using CoulombField = CoulombFieldKernel<0>;
/// @brief Order-one scalar-charge Coulomb field gradient kernel.
using CoulombFieldGradientKernel = CoulombFieldKernel<1>;

}  // namespace libewald
