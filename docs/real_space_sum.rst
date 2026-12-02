Real-space summation
====================

``libewald::real_space_sum`` evaluates the short-range contribution directly
for every particle. Positions are Cartesian coordinates, and each position has
one source tensor of the type declared by the kernel.

.. code-block:: cpp

   #include <libewald/kernels/coulomb.hpp>
   #include <libewald/real_space_sum.hpp>

   libewald::CoulombChargeKernel kernel(0.7);
   libewald::TensorField<double, 3> positions(2);
   libewald::TensorField<double> charges(2);

   positions(1, 0) = 1.0;
   charges(0) = 1.0;
   charges(1) = -1.0;

   auto potential = libewald::real_space_sum(cell, kernel, positions, charges, 6.0);

For each target, the function visits every source and every periodic image
inside the cutoff. It uses the target-minus-source displacement convention.
The central self interaction is excluded, while nonzero periodic images of the
same particle are included.

Both owning ``TensorField`` objects and strided ``TensorFieldView`` objects are
accepted. The returned results form an owning ``TensorField``.

This is a direct pair implementation. Its cost is quadratic in the particle
count for a fixed number of lattice images; it does not yet construct neighbor
lists.
