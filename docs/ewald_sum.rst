Complete Ewald evaluation
=========================

``PreparedPlan::evaluate_into`` combines the real-space sum, nonzero
reciprocal-space sum, self correction, and zero mode:

.. math::

   y_i = y_i^{\mathrm{real}} + y_i^{\mathrm{reciprocal}}
       + y_i^{\mathrm{self}} + y_i^{\mathrm{zero}}.

The self term already carries its subtractive sign in the kernel's self
operator. A complete call supplies the current kernel-specific zero-mode
context; sources and the cell can change independently of the prepared kernel.

Pass ``EwaldCutoffs`` and a vector of ``FieldKernel`` objects to prepare direct
Ewald. Pass ``ParticleMeshParameters``, an FFT backend, and an interpolation
policy to prepare PME. The same output and neighbor-list descriptors are used
by both paths. Select an individual contribution with ``EwaldStage`` when
validating or composing a calculation.

The plan does not resize caller-owned fields or allocate evaluation scratch.
CUDA work is queued on the supplied executor and requires explicit
``synchronize`` before host access.
