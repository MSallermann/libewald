#pragma once

/**
 * @file core.hpp
 * @brief Umbrella header for the dependency-light C++ template layer.
 *
 * This header provides tensors, execution policies, periodic geometry, neighbor
 * lists, and the analytical kernel contract. It does not include Ewald plans,
 * mesh algorithms, built-in kernels, or the C ABI.
 */

#include <libewald/core/cartesian.hpp>
#include <libewald/core/device.hpp>
#include <libewald/core/kernel.hpp>
#include <libewald/core/lattice_vectors.hpp>
#include <libewald/core/neighbor_list.hpp>
#include <libewald/core/periodic_cell.hpp>
#include <libewald/core/real_space_tile.hpp>
#include <libewald/core/slab_padding.hpp>
#include <libewald/core/symmetric_cartesian.hpp>
#include <libewald/core/symmetric_tensor.hpp>
#include <libewald/core/tensor.hpp>
#include <libewald/core/tensor_contraction.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/core/tensor_operations.hpp>
#include <libewald/execution/host.hpp>
