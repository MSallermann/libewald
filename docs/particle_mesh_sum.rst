FFT particle-mesh sum
=====================

``evaluate_into`` with a ``ParticleMeshPlan`` evaluates the complete Ewald
field, using FFTs for the nonzero reciprocal contribution. Real-space, self,
and zero-mode contributions retain the same meaning as in the direct path.

The reciprocal calculation has four stages:

1. Scatter every tensor source onto neighboring grid points.
2. Fourier transform each source component.
3. Apply the reciprocal operator and interpolation correction at retained modes.
4. Inverse transform each result component and gather at particles.

Complete particle-mesh sum
--------------------------

.. code-block:: cpp

   #include <libewald/ewald/particle_mesh.hpp>
   #include <libewald/backends/fftw.hpp>
   #include <libewald/kernels/coulomb_potential.hpp>

   libewald::OpenMPExecutor executor{4};
   libewald::ParticleMeshPlan plan{
       cell, libewald::CoulombPotentialKernel<>{0.7},
       libewald::ParticleMeshParameters<>{
           .grid = {.x = 32, .y = 32, .z = 32},
           .reciprocal_space_cutoff = 8.0,
           .real_space_cutoff = 6.0,
       },
       libewald::FftwBackend<>{executor.concurrency()},
       libewald::CubicBSplineMeshInterpolation<>{}, executor};
   libewald::ParticleMeshWorkspace workspace{plan, executor};
   libewald::TensorField<double> potential(positions.size());
   libewald::AllPairsNeighborList neighbors(positions.size());
   libewald::CoulombPotentialKernel<>::zero_mode_context_type context;

   libewald::evaluate_into(
       plan, positions, charges, potential.view(), context,
       workspace, neighbors, executor);

The plan caches both reciprocal operators and real-space translations. The
prepared call does not resize its workspace. ``update_cell`` rebuilds both
geometry-dependent caches while retaining FFT plans and buffers. See
:doc:`workflow` for neighbor-list and context updates.

Shared field and derivative transforms
--------------------------------------

``PreparedPlan`` accepts a runtime-sized list of kernels with a common source
shape and precision. Each output is paired with its zero-mode context. See
:doc:`workflow` for the complete call site.

The plan assigns sources once, executes one forward transform, applies each
field's reciprocal operator to the shared coefficients, and executes one batched
inverse transform containing all result components. The complete evaluation
then adds each field's real-space, self, and zero-mode contributions. Request
only the reciprocal contribution with ``EwaldStage::reciprocal_space``.

Cell-deformation derivatives use ``StrainDerivativeKernel{kernel}`` in the same
list; see :doc:`strain`. The field count is runtime-selected at preparation.
Kernels and output shapes may differ, and dispatch stays outside numerical loops.

Using the FFTW adapter
----------------------

The transform implementation is selected explicitly when constructing a
particle-mesh plan:

.. code-block:: cpp

   #include <libewald/backends/fftw.hpp>
   #include <libewald/kernels/coulomb_potential.hpp>
   #include <libewald/ewald/mesh/reciprocal.hpp>

   libewald::OpenMPExecutor executor{8};
   libewald::ParticleMeshPlan plan{
       cell,
       libewald::CoulombPotentialKernel<>{0.7},
       libewald::ParticleMeshParameters<>{
           .grid = {.x = 32, .y = 32, .z = 32},
           .reciprocal_space_cutoff = 8.0,
           .real_space_cutoff = 2.0,
       },
       libewald::FftwBackend<>{8},
       libewald::TrilinearMeshInterpolation<>{}, executor,
   };
   libewald::ParticleMeshWorkspace workspace{plan, executor};
   libewald::TensorField<double> potential{positions.size()};
   libewald::particle_mesh_reciprocal_sum_into(
       plan, positions, charges, potential.view(), workspace, executor);

Constructing the plan creates the forward and backward FFT plans and
precomputes the analytical kernel operator for every active mode. Constructing
the plan also precomputes the interpolation correction. Constructing the
workspace allocates the aggregate source and result grids plus one private
source grid per worker. Reusing both objects makes the evaluation itself
allocation-free for libewald-owned field storage. If the cell changes while the grid stays fixed, call
``plan.update_cell(new_cell, executor)``; this rebuilds reciprocal operators and real-space translations while
preserving the FFT plans and workspace buffers.

The grid must be large enough to represent every integer reciprocal-lattice
index inside ``reciprocal_space_cutoff`` without aliasing. Plan construction
checks this condition. The spherical cutoff is intentionally the same as the
direct reciprocal evaluator, which permits mode-for-mode comparisons.

Backend interface
-----------------

``FftBackendFor<Backend, Executor>`` checks the adapter's buffer, transform and
execution interfaces. ``FftwBackend<Real>`` supports host executors;
``CufftBackend<Real>`` supports ``CudaExecutor``. Both directions are
unnormalized, use component-major grids, and support float and double.

An owning FFT buffer exposes a small ``ComplexView`` with real and imaginary
accessors. Numerical tasks capture views, never owning buffers. A plan reports
its buffer size and required scratch bytes before evaluation. The workspace
owns scratch, and ``execute(buffer, scratch, executor)`` submits a transform
using that memory and the supplied execution context.

CPU and CUDA run the same assignment stencil, reciprocal contractions, window
correction, and gather. Host execution scatters into one private source mesh
per worker and merges those meshes. CUDA uses floating-point atomic additions
into one source mesh. The execution layer chooses this policy; analytical
kernels and interpolation policies contain no backend branches. Atomic addition
order may vary, so GPU results need not be bitwise reproducible.

For CUDA, use device field views and the following preparation:

.. code-block:: cpp

   libewald::CudaExecutor executor(0, stream);
   libewald::ParticleMeshPlan plan(
       cell, kernel, parameters, libewald::CufftBackend<Real>{},
       libewald::BSplineMeshInterpolation<4, Real>{}, executor);
   libewald::ParticleMeshWorkspace workspace(plan, executor);
   libewald::evaluate_into(
       plan, positions, sources, output, context, workspace, neighbors, executor);

``PreparedPlan`` uses the same executor and cuFFT adapter for shared
field, spatial-derivative and strain-derivative calculations. It takes the
executor between interpolation and the kernel arguments. Both plan interfaces
use ``update_cell(new_cell, executor)``. Cell updates retain FFT plans and grid
buffers; rebuild neighbor lists and update boundary context separately.

CUDA evaluation queues work without allocating or synchronizing. Keep plans,
workspaces, field buffers and neighbor rows alive until completion. Each
concurrent evaluation needs its own workspace and outputs; cuFFT submissions
serialize handle configuration briefly, then execute asynchronously with each
workspace's independent transform scratch. See :doc:`cuda` and
``examples/cuda_particle_mesh.cu`` for explicit uploads and downloads.

Assignment accuracy
-------------------

The default ``libewald::TrilinearMeshInterpolation<>`` uses cloud-in-cell source
assignment and the same weights for result interpolation. Each operation has
the continuous Fourier window

.. math::

   W(\mathbf n) = \prod_{a=1}^3
   \operatorname{sinc}^2\!\left(\frac{\pi n_a}{N_a}\right).

Because scatter and gather both apply this window, the plan multiplies each
active reciprocal mode by :math:`1/W(\mathbf n)^2`. This compensates the
systematic attenuation of high-frequency modes.

The correction cannot remove position-dependent aliases introduced by sampling
the assignment function on a finite mesh. Those errors decrease as the mesh is
refined. ``libewald::BSplineMeshInterpolation<Order>`` supplies higher-order
cardinal B-spline assignment independently of the FFT backend and analytical
Ewald kernel. Its default order is the cubic, four-point-per-axis assignment.

Prepared object operations
--------------------------

Single-field and multi-field plans share the same preparation interface:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Operation
     - Purpose
   * - ``plan.update_cell(cell, executor)``
     - Rebuild geometry and reciprocal operators, retaining transforms and grid shape.
   * - ``plan.cell()``, ``plan.parameters()``
     - Inspect the prepared cell and cutoffs/grid configuration.
   * - ``Workspace workspace(plan, executor)``
     - Allocate mesh buffers, assignment scratch and FFT work areas once.
   * - ``workspace.supports(plan, executor)``
     - Check grid, component counts, worker capacity and scratch capacity.
       Evaluation additionally validates device compatibility before submitting work.
   * - ``executor.synchronize()``
     - Wait before reading downloaded results or destroying resources used by queued work.

A workspace can be reused after a cell update because the grid shape and
component counts are unchanged. Construct a new plan and workspace when changing
the grid shape or channel set. Preparation and cell updates must not overlap
with evaluations using the same plan.
