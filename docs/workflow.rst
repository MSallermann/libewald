Using libewald
==============

For a first calculation and an explanation of the objects below, read
:doc:`getting_started`. This page describes the C++ interface and the rules
for reusing storage across simulation steps. See :doc:`installation` for linking
libewald into an application.

``examples/prepared_plan.cpp`` is the minimal complete C++ program.
``examples/dipole_observables.cpp`` adds charge and dipole observables;
``examples/coupled_yukawa.cpp`` demonstrates a custom tensor kernel.

C++: prepare, then evaluate
---------------------------

Use ``PreparedPlan`` with an ordered, runtime-sized kernel list. Pair each
output with its boundary context in the same order:

The smallest complete program is ``examples/prepared_plan.cpp``. It uses a
direct Coulomb evaluation and is also registered as the
``libewald_public_api`` CTest smoke test.

.. code-block:: cpp

   #include <libewald/ewald/evaluation.hpp>
   #include <libewald/kernels/cartesian_multipole.hpp>

   libewald::OpenMPExecutor executor{4};
   std::vector<libewald::FieldKernel<>> kernels{
       libewald::CartesianMultipoleKernel<1, 1>{0.8},
       libewald::CartesianMultipoleKernel<1, 2>{0.8},
   };
   // Additional kernels can be appended before preparing the plan.
   libewald::PreparedPlan plan{
       cell, libewald::EwaldCutoffs<>{6.0, 8.0}, kernels, executor};
   auto workspace = plan.make_workspace(executor);
   libewald::TensorField<double, 3> field(positions.size());
   libewald::TensorField<double, 3, 3> gradient(positions.size());
   const libewald::FieldView<const double> p{positions.view()}, s{dipoles.view()};
   std::array outputs{
       libewald::FieldOutput<double>{field.view(), context},
       libewald::FieldOutput<double>{gradient.view(), context},
   };
   libewald::AllPairsNeighborList neighbors(positions.size());

   // Reuse descriptors, storage and scratch; update context in place.
   plan.evaluate_into(p, s, outputs, workspace, neighbors, executor);

The two results above are the potential gradient and Hessian. Negate them
to obtain the electric field and its gradient.

``FieldKernel`` owns its concrete kernel. Numerical loops retain that kernel's
compiled type; runtime dispatch happens around stages. All kernels in a plan
use the same source shape and scalar precision, but their output shapes may
differ. The list length is fixed when the plan is prepared. One kernel uses
exactly the same workflow as several kernels.

``FieldView`` borrows values and owns shape/stride metadata. Construct it outside
repeated calls. ``FieldView::borrow`` also borrows the metadata without allocating.
Strides are scalar elements and include the particle axis; shapes exclude that
axis. ``FieldOutput`` pairs a writable view with a borrowed host context.
Contexts must remain at stable addresses during submission; updating their
contents in place is supported. Input/output aliasing is not supported.

PME uses the same class and evaluation method:

.. code-block:: cpp

   const libewald::EwaldCutoffs<> cutoffs{6.0, 8.0};
   const libewald::ParticleMeshParameters<> mesh_parameters{{32, 32, 32}, cutoffs};
   libewald::PreparedPlan plan{
       cell, mesh_parameters, kernels, libewald::FftwBackend<>{4},
       libewald::DynamicBSplineInterpolation<>{4}, executor};
   auto workspace = plan.make_workspace(executor);

Direct and PME preparation share ``EwaldCutoffs{real_space, reciprocal_space}``.
The former ``ParticleMeshParameters{grid, reciprocal, real}`` constructor is no
longer accepted; migrate to ``ParticleMeshParameters{grid, {real, reciprocal}}``.

PME assigns the sources once, executes one forward FFT, applies the requested
operators, and batches all output components in the inverse FFT. Direct Ewald
shares structure factors; each field projects its modes separately. Real-space
and correction operations run independently for each requested field.

Choose ``FieldKernel<Real, CudaExecutor>`` with ``CudaExecutor`` and
``CufftBackend<Real>`` for CUDA. Pass device-backed views; explicit uploads,
downloads and ``executor.synchronize()`` remain the caller's responsibility.
No executor or stream is retained by the plan. See :doc:`cuda`.

Individual contributions
------------------------

The same method selects complete, real, reciprocal, self, or zero-mode work.
Overwrite is the default; accumulation is explicit:

.. code-block:: cpp

   plan.evaluate_into(p, s, outputs, workspace, neighbors, executor,
                      libewald::EwaldStage::real_space);
   for (auto stage : {libewald::EwaldStage::reciprocal_space,
                      libewald::EwaldStage::self,
                      libewald::EwaldStage::zero_mode}) {
       plan.evaluate_into(p, s, outputs, workspace, neighbors, executor,
                          stage, libewald::WriteMode::add);
   }

Contexts are required only for complete and zero-mode evaluation. Neighbor rows
are used only for complete and real-space evaluation. Pass ``neighbors.view()``
for a built-in Verlet list or a caller-owned neighbor list; rebuilding is explicit.
See :doc:`neighbor_list`. The prepared workflow is the public C++ entry point;
low-level summation functions remain internal building blocks for validation.

After ``plan.update_cell(new_cell, executor)``, update the context, rebuild
neighbors and create a fresh workspace. Old workspaces are rejected before
output writes. FFT plans are retained, but mutable workspace buffers are
separate. Kernel parameters, cutoffs and output fields are fixed for a plan.
Finish outstanding work before changing the cell. Independent workspaces may
be used for concurrent evaluations; do not share outputs or mutable contexts.

Fields and physical quantities
------------------------------

The result shape and meaning come from the supplied kernel. A field derivative
is another kernel supplied by the caller; libewald does not infer a plain
multipole derivative for a custom interaction. The :doc:`kernels` guide lists
all kernel capabilities and what they enable.

Forces and source gradients are local contractions of the resulting fields.
Apply your coupling formulas in the caller, accounting for the field layout
and multipole convention. There is no mandatory observable output bundle or
adapter; see :doc:`observables`.

Cell derivatives are fields too: pass ``StrainDerivativeKernel{kernel}`` to
an ordinary prepared plan, or combine it with the original field in a
``PreparedPlan``. Energy derivatives such as virials require the application's coupling and sign
conventions. When only a global reciprocal contribution is needed,
``PreparedReciprocalStrain`` contracts the Fourier coefficients directly and
avoids inverse FFTs and particle interpolation for strain fields. The local
strain-field API remains useful when particle-resolved results are needed.
See :doc:`strain`.

Python
------

Python follows the same ordered-list workflow through the C API:

.. code-block:: python

   executor = libewald.Executor(threads=4)
   plan = libewald.PreparedPlan(
       cell, [libewald.MultipoleKernel(0.8, 1, 1)], 6.0, 8.0, executor)
   workspace = plan.make_workspace(executor)
   field = np.empty((len(positions), 3))
   plan.evaluate_into(positions, dipoles, [field], workspace, executor,
                      contexts=[context])

Add ``grid=(32, 32, 32)`` for PME. Multiple outputs share Fourier work just
as in C++. See :doc:`python` for buffers, stages, neighbors and CUDA.

Where the code lives
--------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Path under ``include/libewald/``
     - Responsibility
   * - ``c/api.h``, ``c/kernel_abi.h``, ``c/export.hpp``
     - C bindings and compiled custom-kernel exports.
   * - ``ewald/evaluation.hpp``, ``ewald/evaluation/``
     - Runtime-sized prepared field lists and reusable workspaces.
   * - ``ewald/mesh/``
     - Public mesh geometry, interpolation, FFT interfaces, and mesh parameters.
   * - ``ewald/strain.hpp``, ``ewald/spatial_derivatives.hpp``
     - Analytical field derivatives under cell deformation.
   * - ``core/kernel.hpp``, ``kernels/``
     - Kernel contract, analytical kernels, and multipole contractions.
   * - ``ewald/summation/``
     - Individual real, reciprocal, self, and zero-mode contributions for composition and validation.
   * - ``ewald/convergence/``
     - Empirical field-error estimates.
   * - ``core/``
     - Tensor storage, periodic cells, lattice vectors, and neighbor lists.
   * - ``execution/``
     - Execution policies, backend-independent execution concepts, memory adapters, and collective algorithms.
   * - ``ewald/evaluation/dispatch.hpp``, ``ewald/evaluation/state.hpp``
     - Kernel dispatch and prepared state in ``libewald::evaluation``.
   * - ``ewald/mesh/tasks.hpp``, ``ewald/mesh/differentiated.hpp``
     - Numerical mesh tasks in ``libewald::mesh``.
   * - ``execution/gpu/``, ``c/bridge/``
     - Shared device execution and compiled C interface adapters.
   * - ``backends/``
     - FFT adapters. FFTW implementation lives in ``src/backends/fftw.cpp``.

``core.hpp`` is the dependency-light template-layer umbrella. ``ewald/evaluation.hpp``
is the focused prepared-evaluation include, while ``ewald.hpp`` is the complete
C++ umbrella include. Empirical convergence helpers are opt-in through
``ewald/convergence.hpp``.

Namespaces describe responsibility: ``evaluation``, ``mesh``, ``execution``,
``kernels``, ``backends``, ``summation``, and ``c_api::bridge``. The source-tree
guides in ``include/README.md`` and ``include/libewald/README.md`` give a reading
order and trace each numerical stage. Preparation and dispatch machinery remains
internal even though its headers are installed for template instantiation.

The established application names remain available in ``libewald`` through
using-declarations. For example, ``libewald::OpenMPExecutor`` and
``libewald::execution::OpenMPExecutor`` name the same type. Existing public include
paths remain valid. Rebuild C++ dependents after the namespace migration because
canonical type names affect binary symbols; the C ABI remains unchanged.
