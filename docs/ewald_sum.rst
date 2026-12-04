Direct Ewald evaluation
=======================

``evaluate_into`` with an ``EwaldPlan`` combines the real-space sum, nonzero
reciprocal-space sum, self correction, and reciprocal zero mode:

.. math::

   y_i = y_i^\mathrm{real} + y_i^\mathrm{reciprocal}
       - y_i^\mathrm{self} + y_i^\mathrm{zero}.

Use the prepared workflow in :doc:`workflow`. This path evaluates reciprocal
modes directly and remains the reference for particle-mesh validation.

The kernel-specific zero-mode context must describe the current cell and
sources. For a dipole field, it contains the total dipole, cell volume, and
exterior permittivity. It is passed on every evaluation because sources and
cell geometry may change independently of the kernel parameters.

Inputs may be owning ``TensorField`` objects or strided ``TensorFieldView``
objects. The caller supplies the output view and workspace. Cutoff selection
and empirical error estimates are discussed in :doc:`field_convergence` and
:doc:`particle_mesh_convergence`.

CPU and CUDA use the same ``EwaldPlan<Kernel, Executor>`` and ``evaluate_into``
interface. Pass the executor explicitly at construction, cell updates, and
evaluation; the plan retains no executor or stream. All four stages run on the
selected backend. Real space overwrites the result, reciprocal space adds to
it, and one particle loop adds both self correction and the uniform zero mode.

``kernel.self()`` and ``kernel.zero_mode(context)`` are evaluated once on the
host. CUDA captures their values in the queued correction task, so the context
can be reused immediately. Source tensors are never downloaded to compute it.
Evaluation allocates nothing and does not synchronize; keep all device storage
alive until ``executor.synchronize()``. See :doc:`cuda` for the complete workflow.
