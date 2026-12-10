Lattice vectors
===============

``libewald::real_space_vectors`` generates all periodic images of a Cartesian
pair displacement inside a spherical cutoff. The displacement may use any
periodic image; the function normalizes it internally before constructing the
integer search bounds.

.. code-block:: cpp

   #include <libewald/core/lattice_vectors.hpp>

   libewald::PeriodicCell<>::vector_type displacement;
   displacement(0) = 9.0;

   auto images = libewald::real_space_vectors(cell, displacement, 1.1);

For a cell of length ten along the first axis, ``images`` contains the equivalent
displacement ``(-1, 0, 0)``. The zero vector is included when the supplied
displacement is periodic-equivalent to zero. The summation algorithm is
responsible for omitting it for a source's self interaction.

``libewald::reciprocal_space_vectors`` generates every nonzero reciprocal
lattice vector inside a spherical cutoff. It returns both members of each
``+k`` and ``-k`` pair, allowing the direct reciprocal sum to iterate over the
result without additional symmetry factors.

Both generators support triclinic cells. They first derive conservative integer
bounds and then apply the exact Cartesian norm cutoff.
