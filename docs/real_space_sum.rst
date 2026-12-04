Real-space summation
====================

``libewald::real_space_sum`` evaluates the short-range contribution directly
for every particle. Positions are Cartesian coordinates, and each position has
one source tensor of the type declared by the kernel.

.. code-block:: cpp

   #include <libewald/kernels/coulomb_potential.hpp>
   #include <libewald/neighbor_list.hpp>
   #include <libewald/summation/real_space.hpp>

   libewald::CoulombPotentialKernel<> kernel(0.7);
   libewald::TensorField<double, 3> positions(2);
   libewald::TensorField<double> charges(2);

   positions(1, 0) = 1.0;
   charges(0) = 1.0;
   charges(1) = -1.0;
   libewald::AllPairsNeighborList all_pairs(positions.size());

   auto potential = libewald::real_space_sum(
       cell, kernel, positions, charges, 6.0, all_pairs);

For each target, the function visits every source and every periodic image
inside the cutoff. It uses the target-minus-source displacement convention.
The central self interaction is excluded, while nonzero periodic images of the
same particle are included.

Both owning ``TensorField`` objects and strided ``TensorFieldView`` objects are
accepted. The returned results form an owning ``TensorField``.

``AllPairsNeighborList`` gives the direct pair implementation. Its cost is
quadratic in the particle count for a fixed number of lattice images. Repeated
evaluations can pass a ``VerletNeighborList`` or another provider to restrict
the candidate source pairs; see :doc:`neighbor_list`.
