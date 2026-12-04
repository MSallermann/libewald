Using libewald
==============

Start with ``examples/dipole_observables.cpp`` or
``examples/dipole_observables.py``. Both compute fields for charges and dipoles,
then energies, translational forces, source gradients, and torques. Both check
one force and one torque against finite differences of the total energy.

The workflow is: prepare a plan, allocate workspace and outputs, then reuse
those objects for each evaluation. There is no separate allocating or "fast"
entry point.

C++: prepare, then evaluate
---------------------------

.. code-block:: cpp

   #include <libewald/direct.hpp>
   #include <libewald/kernels/multipole.hpp>

   libewald::OpenMPExecutor executor{4};
   libewald::EwaldPlan plan{
       cell, libewald::MultipoleKernel<1, 0>{0.8},
       libewald::EwaldCutoffs<>{.real_space = 6.0, .reciprocal_space = 8.0}};
   libewald::EwaldWorkspace<libewald::MultipoleKernel<1, 0>> workspace{
       positions.size(), executor.concurrency()};
   libewald::TensorField<double, 3> field(positions.size());
   libewald::AllPairsNeighborList neighbors(positions.size());

   // Repeat this call after updating positions, dipoles, and boundary data.
   libewald::evaluate_into(
       plan, positions, dipoles, field.view(), zero_mode_context,
       workspace, neighbors, executor);

``evaluate_into`` overwrites outputs. Inputs and outputs can be strided views.
A ``VerletNeighborList`` or a caller-provided candidate list can replace
``AllPairsNeighborList``; see :doc:`neighbor_list`. Rebuild it when necessary.

For PME, use ``ParticleMeshPlan`` and ``ParticleMeshWorkspace`` from
``<libewald/particle_mesh.hpp>``. The evaluation call has exactly the same
argument order. The plan owns the mesh, cutoffs, cached periodic translations,
and FFT plans. To evaluate several fields from the same sources, use
``ParticleMeshFieldPlan`` and ``ParticleMeshFieldWorkspace`` with tuples of
output views and zero-mode contexts. The same ``evaluate_into`` call shares
assignment and the source FFT automatically; see :doc:`particle_mesh_sum`.

After a cell change, call ``plan.update_cell(new_cell)``, update the zero-mode
context, and rebuild the neighbor list. Kernel parameters and cutoffs are fixed
for a plan; construct a new plan to change them. Workspace requirements are
explained in :doc:`performance`. Do not share a mutable workspace or output
array between concurrent evaluations.

Fields and physical quantities
------------------------------

The result shape and meaning come from the supplied kernel. A field derivative
is another kernel supplied by the caller; libewald does not infer a plain
multipole derivative for a custom interaction. The :doc:`kernels` guide lists
all kernel capabilities and what they enable.

Forces and source gradients are local contractions of the resulting fields.
Use the functions in ``<libewald/kernels/multipole_observables.hpp>`` for
Cartesian multipoles, or your own coupling formulas. There is no mandatory
observable output bundle or adapter; see :doc:`observables`.

Cell derivatives are fields too: pass ``StrainDerivativeKernel{kernel}`` to
an ordinary prepared plan, or combine it with the original field in a
``ParticleMeshFieldPlan``. Energy derivatives such as virials are application
postprocessing. See :doc:`strain`.

Python
------

``PreparedEwald`` and ``PreparedParticleMesh`` own their C++ workspace. Allocate
an output buffer and call ``evaluate`` on either:

.. code-block:: python

   evaluator = libewald.PreparedEwald(
       cell, libewald.MultipoleKernel(0.8, multipole_order=1, derivative_order=0),
       real_space_cutoff=6.0, reciprocal_space_cutoff=8.0,
       particle_capacity=len(positions), threads=4,
   )
   field = np.empty((len(positions), 3))
   evaluator.evaluate(positions, dipoles, field, zero_mode_context=context)

See :doc:`python` for output shapes and PME construction. Shared multi-channel
FFT evaluation is currently a C++ capability; separate Python evaluators do
not share transforms.

Where the code lives
--------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Path under ``include/libewald/``
     - Responsibility
   * - ``direct.hpp``, ``particle_mesh.hpp``
     - Complete prepared evaluations: the normal application entry points.
   * - ``direct/``
     - Direct-plan geometry and reusable workspace.
   * - ``mesh/``
     - Mesh plans, shared field channels, interpolation, FFT interface, reciprocal stage.
   * - ``strain.hpp``
     - Analytical field derivatives under cell deformation.
   * - ``kernel.hpp``, ``kernels/``
     - Kernel contract, analytical kernels, and multipole contractions.
   * - ``summation/``
     - Individual real, reciprocal, self, and zero-mode contributions for composition and validation.
   * - ``convergence/``
     - Empirical field-error estimates and PME refinement studies.
   * - ``detail/``
     - Internal implementation; not an application interface.
   * - ``backends/``
     - FFT adapters. FFTW implementation lives in ``src/backends/fftw.cpp``.

Tensor storage, periodic cells, neighbor lists, and execution policies remain
small independent headers at the root. ``ewald.hpp`` is the umbrella include.
