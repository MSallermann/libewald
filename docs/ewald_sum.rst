Complete Ewald evaluation
=========================

``PreparedPlan::evaluate_into`` combines the real-space sum, nonzero
reciprocal-space sum, self correction, zero mode, and (when selected) boundary
correction:

.. math::

   y_i = y_i^{\mathrm{real}} + y_i^{\mathrm{reciprocal}}
       + y_i^{\mathrm{self}} + y_i^{\mathrm{zero}} + y_i^{\mathrm{boundary}}.

The self term already carries its subtractive sign in the kernel's self
operator. A complete call supplies the current kernel-specific zero-mode
context; sources and the cell can change independently of the prepared kernel.

Pass ``EwaldCutoffs`` and a vector of ``FieldKernel`` objects to prepare direct
Ewald. Pass ``ParticleMeshParameters``, an FFT backend, and an interpolation
policy to prepare PME. The same output and neighbor-list descriptors are used
by both paths. Select an individual contribution with ``EwaldStage`` when
validating or composing a calculation.

Automatic vacuum padding
-------------------------

``pad_slab`` can construct a padded cell from the occupied particle interval
along the slab normal. It adds at least the requested distance on each side,
preserves triclinic in-plane skew, and returns translated copies of the
positions:

.. code-block:: cpp

   auto padded = libewald::pad_slab(cell, positions, 12.0);
   libewald::PreparedPlan plan(padded.cell, cutoffs, kernels, executor);
   plan.evaluate_into(padded.positions.view(), sources, outputs, workspace,
                      neighbors, executor);

The input cell is never shrunk and the input positions are not modified. The
returned cell and positions must be used together. The padding helper only
chooses the 3D periodic geometry; it does not change the boundary condition
of the Ewald calculation.

Slab boundary correction
------------------------

Both plan parameter records accept an opt-in slab boundary convention. It
keeps the existing 3D Ewald/PME calculation and adds the fast
Yeh--Berkowitz-style leading vacuum correction through the kernel's general
boundary hook:

.. code-block:: cpp

   libewald::EwaldCutoffs<> cutoffs{6.0, 8.0};
   cutoffs.boundary.condition = libewald::BoundaryCondition::slab;
   libewald::PreparedPlan plan(cell, cutoffs, kernels, executor);

The slab normal is derived from the cross product of the first two lattice
vectors, so triclinic cells are handled in Cartesian space. Set
``cutoffs.boundary.normal`` when the physical normal needs to be specified
explicitly. ``ParticleMeshParameters`` exposes the same ``boundary`` member.
The correction is available as ``EwaldStage::boundary`` and is included by a
complete evaluation.

This is a scalable 3D-vacuum correction, not the exact mixed-space 2D Ewald
solver. An exact open-normal solver would require a separate discrete-parallel
/ continuous-normal reciprocal backend; kernels without a boundary hook are
rejected when a slab plan is prepared.

The plan does not resize caller-owned fields or allocate evaluation scratch.
CUDA work is queued on the supplied executor and requires explicit
``synchronize`` before host access.
