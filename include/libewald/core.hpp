#pragma once

/**
 * @file core.hpp
 * @brief Umbrella header for the dependency-light C++ template layer.
 *
 * This header provides tensors, execution policies, periodic geometry, neighbor
 * lists, and the analytical kernel contract. It does not include Ewald plans,
 * mesh algorithms, built-in kernels, or the C ABI.
 *
 * Read core/tensor.hpp for a single fixed-shape value, core/tensor_field.hpp
 * for particle fields and borrowed views, and core/periodic_cell.hpp for the
 * periodic geometry. core/kernel.hpp defines the analytical interaction contract;
 * kernels/coulomb_potential.hpp is a concrete implementation to read alongside it.
 * For an application calculation, start with ewald/evaluation.hpp and the
 * complete examples/prepared_plan.cpp program. include/README.md maps the source.
 */

#include <libewald/core/cartesian.hpp>
#include <libewald/core/device.hpp>
#include <libewald/core/kernel.hpp>
#include <libewald/core/lattice_vectors.hpp>
#include <libewald/core/neighbor_list.hpp>
#include <libewald/core/periodic_cell.hpp>
#include <libewald/core/real_space_tile.hpp>
#include <libewald/core/symmetric_cartesian.hpp>
#include <libewald/core/symmetric_tensor.hpp>
#include <libewald/core/tensor.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/core/tensor_operations.hpp>
#include <libewald/execution/host.hpp>
