#pragma once

#include <libewald/ewald_sum.hpp>
#include <libewald/execution.hpp>
#include <libewald/fft.hpp>
#include <libewald/field_convergence.hpp>
#include <libewald/grid.hpp>
#include <libewald/kernel_contraction.hpp>
#include <libewald/mesh_interpolation.hpp>
#include <libewald/multipole_observables.hpp>
#include <libewald/neighbor_list.hpp>
#include <libewald/observables.hpp>
#include <libewald/particle_mesh_convergence.hpp>
#include <libewald/particle_mesh_ewald_sum.hpp>
#include <libewald/particle_mesh_field.hpp>
#include <libewald/particle_mesh_sum.hpp>
#include <libewald/periodic_virial.hpp>
#include <libewald/reciprocal_space_sum.hpp>
#ifdef LIBEWALD_HAS_FFTW
#include <libewald/backends/fftw.hpp>
#endif

namespace libewald
{
/**
 * @brief Print a greeting for a basic binding test.
 * @return The value 42.
 */
int hello();

}  // namespace libewald
