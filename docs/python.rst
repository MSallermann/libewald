Python interface
================

The Python interface provides periodic-cell geometry, the Coulomb,
dipole--dipole, quadrupole--quadrupole, and Yukawa kernels, and the complete Ewald sum. Inputs use
Python's buffer protocol and must expose native ``float64`` values. NumPy arrays,
``memoryview`` objects, ``array.array('d')`` values, and other compatible
buffer providers are accepted. Strided buffers, including ordinary NumPy
slices, are supported. Particle fields use the exported buffer storage and
strides directly; the small lattice and zero-mode vectors are copied into
owning C++ values.

Coulomb charges
---------------

.. code-block:: python

   import libewald
   import numpy as np

   cell = libewald.PeriodicCell(np.diag([10.0, 10.0, 10.0]))
   kernel = libewald.CoulombChargeKernel(alpha=0.7)
   positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
   charges = np.array([1.0, -1.0])

   potential = libewald.ewald_sum(
       cell,
       kernel,
       positions,
       charges,
       real_space_cutoff=6.0,
       reciprocal_space_cutoff=8.0,
   )

The lattice vectors are the **columns** of the array passed to
``PeriodicCell``. Coulomb summation fixes the average potential by setting the
reciprocal zero mode to zero.

Point dipoles
-------------

Dipole summation needs a zero-mode context describing the total dipole, cell
volume, and exterior relative permittivity. The default exterior permittivity
is infinity, corresponding to conducting boundary conditions.

.. code-block:: python

   dipoles = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
   zero_mode = libewald.DipoleZeroModeContext(
       total_dipole=dipoles.sum(axis=0),
       volume=cell.volume,
       external_permittivity=1.0,  # Vacuum boundary.
   )

   field = libewald.ewald_sum(
       cell,
       libewald.DipoleDipoleKernel(alpha=0.7),
       positions,
       dipoles,
       real_space_cutoff=6.0,
       reciprocal_space_cutoff=8.0,
   )

The returned NumPy array has shape ``(N,)`` for Coulomb potentials and
``(N, 3)`` for dipole fields. The direct calculation releases Python's global
interpreter lock while evaluating the real-space and reciprocal-space sums.
OpenMP uses its runtime thread count, which can be configured through the
standard ``OMP_NUM_THREADS`` environment variable.

The order-one dipole kernel returns the Cartesian field gradient with shape
``(N, 3, 3)``. The first component axis is the field component and the second
is the derivative direction:

.. code-block:: python

   field_gradient = libewald.ewald_sum(
       cell,
       libewald.DipoleFieldGradientKernel(alpha=0.7),
       positions,
       dipoles,
       real_space_cutoff=6.0,
       reciprocal_space_cutoff=8.0,
       zero_mode_context=zero_mode,
   )

Cartesian quadrupoles
---------------------

Quadrupoles use arrays with shape ``(N, 3, 3)``. The kernel returns the
corresponding rank-two field gradients and has a vanishing reciprocal zero
mode.

.. code-block:: python

   quadrupoles = np.zeros((len(positions), 3, 3))
   quadrupoles[0] = np.diag([1.0, -0.5, -0.5])

   field_gradient = libewald.ewald_sum(
       cell,
       libewald.QuadrupoleQuadrupoleKernel(alpha=0.7),
       positions,
       quadrupoles,
       real_space_cutoff=6.0,
       reciprocal_space_cutoff=8.0,
   )

Yukawa charges
--------------

The Yukawa interaction has a finite reciprocal zero mode. Its context contains
the total charge and cell volume; neutrality is not required.

.. code-block:: python

   kernel = libewald.YukawaChargeKernel(alpha=0.7, kappa=1.2)
   zero_mode = libewald.YukawaZeroModeContext(
       total_charge=charges.sum(),
       volume=cell.volume,
   )

   screened_potential = libewald.ewald_sum(
       cell,
       kernel,
       positions,
       charges,
       real_space_cutoff=6.0,
       reciprocal_space_cutoff=8.0,
       zero_mode_context=zero_mode,
   )
