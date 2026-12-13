Your first calculation
======================

libewald evaluates the field produced by periodically repeated sources. A
source is the quantity carried by each particle, such as a charge or a dipole.
A kernel defines how that source produces a field. For example, the Coulomb
potential kernel takes one charge per particle and returns one potential per
particle. A dipole potential kernel takes three source components and returns one
potential value. Its first spatial derivative is the negative electric field.

The library supplies direct Ewald and particle-mesh Ewald (PME). Both split the
calculation into a short-range sum over particle pairs and a smooth long-range
sum in reciprocal space. Direct Ewald evaluates the latter using Fourier modes
directly; PME uses a regular mesh and FFTs. Here, "direct" does not mean a bare
real-space cutoff calculation.

Choose an interface
-------------------

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - Interface
     - Use it for
     - First complete example
   * - Python
     - Numerical experiments and applications using NumPy or device arrays.
     - ``examples/prepared_plan.py``
   * - C++
     - Simulation integration and defining new analytical kernels.
     - ``examples/prepared_plan.cpp``
   * - C
     - Applications needing a compiled ABI, including other language bindings.
     - ``examples/prepared_plan.c``

First follow :doc:`installation`. All three examples calculate the same scalar
potential and use the same underlying evaluator.

A neutral two-charge system
---------------------------

The following is a complete Python calculation:

.. literalinclude:: ../examples/prepared_plan.py
   :language: python
   :start-at: import numpy

``cell`` contains the three lattice vectors as columns. Here it describes a
cube of side length 6. Each row of ``positions`` contains a particle's Cartesian
coordinates; the corresponding entry of ``charges`` contains its source value.
The charges sum to zero, as required by this periodic Coulomb potential kernel.
Its convention fixes the average potential to zero.

``CoulombPotentialKernel(0.8)`` selects a Gaussian splitting parameter of 0.8
in inverse-length units. The two numbers ``4.0`` and ``5.0`` in ``PreparedPlan``
are the real-space cutoff (length) and reciprocal-space cutoff (inverse length).
Reciprocal vectors include the factor of :math:`2\pi`. These parameters are
illustrative, not a promised error tolerance. Check convergence for your system
and the physical quantity you need; see :doc:`field_convergence`.

libewald does not convert physical units. Coordinates, cutoffs, kernel
parameters, and source moments must use a consistent unit convention. The
Coulomb kernel uses :math:`1/r`; an application needing an electrostatic unit
prefactor applies it consistently to its physical quantities.

``potential[i]`` is the resulting periodic potential at particle ``i``, including
the Ewald self correction. It is not a force or a per-particle energy. In this
scalar example, the interaction energy in the same units is
``0.5 * charges @ potential``. Multipole energy and force contractions require
their own conventions; see :doc:`observables`.

Why prepare a plan?
-------------------

A simulation evaluates many configurations with the same interaction and
numerical settings. Preparation avoids rebuilding reusable data at each step:

* The **kernel** specifies the interaction and its parameters.
* The **executor** chooses where work runs and, on CPU, the thread count.
* The **plan** stores the cell, cutoffs, requested kernels, and prepared data.
* The **workspace** supplies temporary storage for one evaluation.
* The **output array** is storage supplied by the caller for the result.

Create these objects once. Update positions and sources, then call
``evaluate_into`` repeatedly with the same workspace and output arrays. The
list ``[potential]`` has one entry for the one requested kernel. With several
kernels, output arrays follow the same order. Outputs are overwritten by default.
Python calls finish before returning; the C and C++ CUDA interfaces require
explicit synchronization.

A **zero-mode context** supplies system-wide quantities needed for the
zero-wavevector or boundary contribution, such as the total dipole and cell
volume. The scalar example needs no additional context. Dipole calculations
do; the next example in :doc:`python` shows how to construct one.

Switch to PME
-------------

Replace the plan constructor in the example with:

.. code-block:: python

   plan = ew.PreparedPlan(
       cell, [ew.CoulombPotentialKernel(0.8)], 4.0, 5.0, executor,
       grid=(24, 24, 24), spline_order=6,
   )

Then create a workspace for this new plan. The remaining evaluation code is
unchanged. ``grid`` is the number of mesh nodes along each lattice direction.
``spline_order`` controls how many nodes along each direction participate when
transferring a particle to or from the mesh. Larger meshes and interpolation
orders generally reduce mesh error at extra cost. PME adds mesh approximation
error to the truncation errors controlled by the Ewald parameters.

Do not reuse a workspace from a different plan. If the cell changes, call
``plan.update_cell`` and create a fresh workspace; also update any boundary
contexts and rebuild neighbor lists. If cutoffs or kernel parameters change,
construct a new plan. See :doc:`workflow` for the full reuse rules.

Where to go next
----------------

* :doc:`python`, :doc:`c_api`, and :doc:`workflow` explain interface-specific use.
* :doc:`multipoles` introduces Cartesian and tesseral moments and their basis.
  :doc:`tensors` and :doc:`kernels` describe storage and packed results.
  Allocate outputs from the kernel's reported shape rather than assuming every
  derivative is a full Cartesian array.
* :doc:`observables` explains energies, forces, and source derivatives.
* :doc:`strain` explains cell derivatives and global virial reductions. Use the
  global reciprocal reduction when you need only a sum, to avoid constructing
  and interpolating particle-resolved reciprocal strain fields.
* :doc:`performance` and :doc:`neighbor_list` cover repeated calculations.
