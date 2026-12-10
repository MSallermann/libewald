/**
 * @file prepared_plan.cpp
 * @brief Minimal direct-Ewald evaluation through the public C++ API.
 *
 * This example follows the supported workflow: construct a kernel list, prepare
 * one plan, allocate one workspace, and reuse it for evaluations.
 */

#include <array>
#include <iostream>
#include <libewald/core/neighbor_list.hpp>
#include <libewald/core/periodic_cell.hpp>
#include <libewald/core/tensor_field.hpp>
#include <libewald/ewald/evaluation.hpp>
#include <libewald/kernels/coulomb_potential.hpp>
#include <vector>

int main()
{
    using namespace libewald;

    Tensor<double, 3, 3> lattice;
    lattice(0, 0) = 6.0;
    lattice(1, 1) = 6.0;
    lattice(2, 2) = 6.0;
    const PeriodicCell cell(lattice);

    TensorField<double, 3> positions(2);
    positions(0, 0) = 1.0;
    positions(0, 1) = 1.0;
    positions(0, 2) = 1.0;
    positions(1, 0) = 3.0;
    positions(1, 1) = 2.0;
    positions(1, 2) = 2.0;

    // Neutral charges avoid an undefined average Coulomb potential in a
    // periodic cell. The empty context selects the zero-mode convention of the
    // Coulomb kernel, which fixes that average to zero.
    TensorField<double> charges(2);
    charges(0) = 1.0;
    charges(1) = -1.0;

    OpenMPExecutor                   executor{2};
    const std::vector<FieldKernel<>> kernels{CoulombPotentialKernel<>{0.8}};
    PreparedPlan                     plan(cell, EwaldCutoffs<>{4.0, 5.0}, kernels, executor);
    auto                             workspace = plan.make_workspace(executor);

    TensorField<double>                              potential(2);
    CoulombPotentialKernel<>::zero_mode_context_type context;
    const std::array           outputs{FieldOutput<double>{potential.view(), context}};
    const AllPairsNeighborList neighbors(positions.size());

    plan.evaluate_into(positions.view(), charges.view(), outputs, workspace, neighbors, executor);

    std::cout << "Potential: " << potential(0) << ", " << potential(1) << '\n';
}
