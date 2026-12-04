Python prepared evaluation
==========================

Both direct and particle-mesh evaluation use a retained evaluator and a
caller-owned output buffer. ``examples/dipole_observables.py`` demonstrates
charges and dipoles, energies, forces, source gradients, torques, and finite
difference checks.

Direct evaluation
-----------------

.. code-block:: python

   import numpy as np
   import libewald

   cell = libewald.PeriodicCell(np.eye(3) * 8.0)
   positions = np.array([[0.5, 0.0, 0.0], [2.0, 1.0, 0.0]])
   dipoles = np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0]])
   context = libewald.MultipoleZeroModeContext(
       dipoles.sum(axis=0), cell.volume, external_permittivity=np.inf)
   evaluator = libewald.PreparedEwald(
       cell, libewald.MultipoleKernel(0.8, multipole_order=1, derivative_order=0),
       real_space_cutoff=5.0, reciprocal_space_cutoff=6.0,
       threads=4)
   field = np.empty((len(positions), 3))
   evaluator.evaluate(positions, dipoles, field, zero_mode_context=context)

Repeat ``evaluate`` with updated inputs; it overwrites ``field``. Direct evaluation
stores reciprocal modes, so particle count may change without rebuilding the
evaluator. Construct a new evaluator if kernel parameters
change; ``update_cell`` prepares any additional mode storage required by a new cell.

PME evaluation
--------------

Use the same evaluation call with a different prepared evaluator:

.. code-block:: python

   evaluator = libewald.PreparedParticleMesh(
       cell, libewald.MultipoleKernel(0.8, multipole_order=1, derivative_order=0),
       real_space_cutoff=5.0, reciprocal_space_cutoff=6.0,
       grid=libewald.GridShape(32, 32, 32), spline_order=4,
       threads=4, fft_threads=4)
   evaluator.evaluate(positions, dipoles, field, zero_mode_context=context)

Spline order is the number of supporting points per axis: order 2 is
trilinear, order 4 is cubic. Supported orders are 1 through 8. The grid must
cover the reciprocal cutoff; ``minimum_particle_mesh_grid(cell, cutoff)``
returns the minimum representable dimensions, not an accuracy recommendation.

``threads`` controls particle and mesh loops; ``fft_threads`` controls FFTW.
The C++ multi-channel shared-FFT path is not yet exposed in Python. Separate
prepared evaluators each perform their own transforms.

Buffers and result shapes
-------------------------

Inputs and outputs use the buffer protocol: NumPy arrays are not required.
Buffers must contain native ``float64`` values with the expected shapes.
Strided views are supported. Output buffers must be writable and must not
overlap inputs. Exported buffers remain acquired throughout the C++ call.

``CoulombPotentialKernel`` and ``YukawaChargeKernel`` take scalar sources of
shape ``(N,)`` and return scalar potentials of shape ``(N,)``.
For multipoles, construct a kernel with explicit source and derivative orders:

.. code-block:: python

   kernel = libewald.MultipoleKernel(
       0.8, multipole_order=1, derivative_order=0)

.. list-table:: Supported multipole specializations for N particles
   :header-rows: 1

   * - Multipole order
     - Derivative order
     - Convention
     - Sources
     - Output
   * - 0
     - 0
     - ``physical_field``
     - ``(N,)``
     - ``(N, 3)``
   * - 0
     - 1
     - ``physical_field``
     - ``(N,)``
     - ``(N, 3, 3)``
   * - 1
     - 0
     - ``physical_field``
     - ``(N, 3)``
     - ``(N, 3)``
   * - 1
     - 1
     - ``physical_field``
     - ``(N, 3)``
     - ``(N, 3, 3)``
   * - 2
     - 1
     - ``raw_derivative``
     - ``(N, 3, 3)``
     - ``(N, 3, 3)``

``MultipoleKernel`` is a factory selecting a compiled C++ specialization, not
a Python class. The table lists every supported combination; other orders or
conventions raise ``ValueError``. C++ users can instantiate further orders
directly. The default convention is ``MultipoleKernelConvention.physical_field``;
for the quadrupole row, pass
``convention=libewald.MultipoleKernelConvention.raw_derivative``. Returned
kernels expose read-only ``alpha``, ``multipole_order``, ``derivative_order``,
and ``convention`` properties and work with both prepared evaluators.

All kernels take ``alpha``; Yukawa additionally takes ``kappa``. Field kernels
of order zero require ``MultipoleZeroModeContext``. Derivative kernels with
a vanishing boundary contribution may omit it. Yukawa requires
``YukawaZeroModeContext(total_charge, volume)``. The Coulomb potential uses an
empty context and fixes its zero Fourier mode to zero.

Neighbor lists and changing cells
---------------------------------

.. code-block:: python

   neighbors = libewald.VerletNeighborList()
   neighbors.rebuild(cell, positions, cutoff=5.0, skin=0.5, threads=4)
   evaluator.evaluate(positions, dipoles, field,
                      zero_mode_context=context, neighbor_list=neighbors)

Without a supplied list, the evaluation uses all particle pairs. Use
``neighbors.needs_rebuild(cell, positions, cutoff=5.0, threads=4)`` to decide when to
rebuild. Both operations select their thread count independently; the default
``threads=0`` uses the OpenMP runtime default. After changing the cell, call ``evaluator.update_cell(new_cell)``,
rebuild neighbors, and update the zero-mode context. PME updates retain FFT
plans and buffers, but reject a cell whose reciprocal cutoff no longer fits
the fixed grid.

Cell derivatives and postprocessing
-----------------------------------

``StrainDerivativeKernel(kernel)`` adapts any of the bound built-in kernels to
analytical field derivatives under cell deformation. Use the result as the
kernel of ``PreparedEwald`` or ``PreparedParticleMesh``, and call ``evaluate``
with an output buffer whose shape appends ``(3, 3)`` to the original field.
The zero-mode context is the same type as for the original kernel.
See :doc:`strain` for an example and the fixed-source convention.

Python currently exposes single-channel prepared plans. Separate evaluations
of the field and strain response repeat the source FFT; C++ can combine them
in ``PreparedPlan``. Both Python evaluations reuse their own buffers
and FFT plans.

Forces, source gradients, and torques are computed directly from the fields;
see :doc:`observables`. Python accepts the built-in bound kernels. Supporting a
custom C++ kernel in Python requires binding its prepared evaluator; passing a
Python callable does not implement the C++ kernel contract.
