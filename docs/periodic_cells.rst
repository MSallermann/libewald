Periodic cells
==============

``libewald::PeriodicCell<>`` stores the geometry of a three-dimensional periodic
cell. The three real-space lattice vectors are the columns of the lattice
matrix ``A``. Fractional and Cartesian coordinates are related by

.. math::

   \mathbf r = A\mathbf s.

For example, an orthorhombic cell can be constructed as follows:

.. code-block:: cpp

   #include <libewald/core/periodic_cell.hpp>

   libewald::PeriodicCell<>::matrix_type lattice;
   lattice(0, 0) = 2.0;
   lattice(1, 1) = 3.0;
   lattice(2, 2) = 4.0;

   libewald::PeriodicCell<> cell(lattice);
   double volume = cell.volume();  // 24

   libewald::PeriodicCell<>::vector_type fractional;
   fractional(0) = 0.5;
   auto cartesian = cell.fractional_to_cartesian(fractional);

The reciprocal lattice matrix is

.. math::

   B = 2\pi (A^T)^{-1}.

Its columns are reciprocal lattice vectors and therefore satisfy

.. math::

   \mathbf b_i \mathbin{\cdot} \mathbf a_j = 2\pi\delta_{ij}.

The inverse and reciprocal matrices are calculated once during construction.
Orthorhombic and triclinic cells use the same interface.
