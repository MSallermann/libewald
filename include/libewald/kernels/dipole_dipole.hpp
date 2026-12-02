#pragma once

/**
 * @file dipole_dipole.hpp
 * @brief Backward-compatible name for the order-zero dipole field kernel.
 */

#include <libewald/kernels/dipole_field.hpp>

namespace libewald
{
/**
 * @brief Gaussian Ewald splitting of the dipole--dipole field kernel.
 *
 * This is the order-zero ``DipoleFieldKernel``. Applying its Hessian of
 * ``1 / r`` to a point dipole produces the electric field.
 */
class DipoleDipoleKernel : public DipoleFieldKernel<0>
{
   public:
    using DipoleFieldKernel<0>::DipoleFieldKernel;
};

static_assert(EwaldKernel<DipoleDipoleKernel>);

}  // namespace libewald
