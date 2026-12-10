Real-space summation
====================

For repeated calculations, ``RealSpacePlan`` provides the same prepared
interface for CPU and CUDA. The executor selects storage and execution:

.. code-block:: cpp

   #include <libewald/ewald/real_space.hpp>

   using Real = double;
   using Executor = libewald::OpenMPExecutor;
   Executor executor(4);
   libewald::RealSpacePlan plan(cell, kernel, cutoff, executor);
   libewald::VerletNeighborList<Real, Executor> neighbors;
   neighbors.rebuild(cell, positions, cutoff, skin, executor);

   if (neighbors.needs_rebuild(cell, positions, cutoff, executor))
       neighbors.rebuild(cell, positions, cutoff, skin, executor);
   plan.evaluate_into(positions.view(), sources.view(), results.view(), neighbors.view(), executor);

Evaluation overwrites caller-owned results and performs no allocations. Use
``CudaExecutor`` and device field views with the same plan and neighbor-list
interfaces for GPU execution; see :doc:`cuda` for explicit transfers and stream
lifetimes. ``NeighborListView`` accepts externally managed full directed CSR
rows, and ``AllPairsNeighborList`` provides an unfiltered reference through the
same ``evaluate_into`` method.

The complete CPU/GPU direct-Ewald and CPU PME evaluators use the same per-target
real-space accumulator. Periodic image handling and contractions therefore
have one implementation across these paths.

Mathematical definition
-----------------------

Positions are Cartesian coordinates, and each position has one source tensor
of the type declared by the kernel. For each target, the plan visits candidate
sources and periodic images inside the cutoff, using the target-minus-source
displacement convention:

.. math::

   y_i^{\mathrm{real}} = \sum_j \sum_{\mathbf n}'
   T_\mathrm{sr}(\mathbf r_i - \mathbf r_j + A\mathbf n) s_j.

The prime excludes the central self interaction. Nonzero periodic images of
the same particle remain in the sum.

Pass strided ``TensorFieldView`` objects, or obtain views from owning fields
with ``view()``. Evaluation writes into the supplied output view.

``AllPairsNeighborList`` gives the direct pair implementation. Its cost is
quadratic in the particle count for a fixed number of lattice images. A
``VerletNeighborList`` or another provider restricts the candidate source pairs;
see :doc:`neighbor_list`.
