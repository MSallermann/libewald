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

   #include <libewald/particle_mesh.hpp>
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
       libewald::CubicBSplineMeshInterpolation<>{}};
   libewald::ParticleMeshWorkspace workspace{plan, executor.concurrency()};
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

When a field and its spatial derivatives use the same source distribution, the
forward source transform can be shared. ``ParticleMeshFieldPlan`` provides this
path for several reciprocal kernels:

.. code-block:: cpp

   using Field = libewald::MultipoleKernel<0, 0>;
   using Gradient = libewald::MultipoleKernel<0, 1>;
   libewald::ParticleMeshFieldPlan plan{
       cell,
       parameters,
       libewald::FftwBackend<>{},
       libewald::TrilinearMeshInterpolation<>{},
       Field{0.7},
       Gradient{0.7},
   };
   libewald::ParticleMeshFieldWorkspace workspace{plan, executor.concurrency()};

   libewald::TensorField<double, 3> field{positions.size()};
   libewald::TensorField<double, 3, 3> gradient{positions.size()};
   auto results = std::tuple{field.view(), gradient.view()};
   libewald::evaluate_into(
       plan, positions, charges, results, std::tuple{context, context},
       workspace, neighbors, executor);

The plan assigns the sources once, executes one forward transform, applies each
channel's reciprocal operator to the shared Fourier coefficients, and executes
one batched inverse transform containing all result component grids. The
complete ``evaluate_into`` entry point additionally applies the
real-space, self, and zero-mode terms independently for each channel.

Cell-deformation derivatives use another ordinary channel:
``StrainDerivativeKernel{kernel}``. Put it alongside the base kernel in the
same ``ParticleMeshFieldPlan`` and call ``evaluate_into``. Both channels share
the source FFT, and all output components use the existing batched inverse
transform. See :doc:`strain` for the full call site.

Using the FFTW adapter
----------------------

The transform implementation is selected explicitly when constructing a
particle-mesh plan:

.. code-block:: cpp

   #include <libewald/backends/fftw.hpp>
   #include <libewald/kernels/coulomb_potential.hpp>
   #include <libewald/mesh/reciprocal.hpp>

   libewald::ParticleMeshPlan plan{
       cell,
       libewald::CoulombPotentialKernel<>{0.7},
       libewald::ParticleMeshParameters<>{
           .grid = {.x = 32, .y = 32, .z = 32},
           .reciprocal_space_cutoff = 8.0,
           .real_space_cutoff = 2.0,
       },
       libewald::FftwBackend<>{8},
   };

   libewald::OpenMPExecutor executor{8};
   libewald::ParticleMeshWorkspace workspace{plan, executor.concurrency()};
   libewald::TensorField<double> potential{positions.size()};
   libewald::particle_mesh_reciprocal_sum_into(
       plan, positions, charges, potential.view(), workspace, executor);

Constructing the plan creates the forward and backward FFT plans and
precomputes the analytical kernel operator for every active mode. Constructing
the plan also precomputes the interpolation correction. Constructing the
workspace allocates the aggregate source and result grids plus one private
source grid per worker. Reusing both objects makes the evaluation itself
allocation-free for libewald-owned field storage. If the cell changes while the grid stays fixed, call
``plan.update_cell(new_cell)``; this rebuilds reciprocal operators and real-space translations while
preserving the FFT plans and workspace buffers.

The grid must be large enough to represent every integer reciprocal-lattice
index inside ``reciprocal_space_cutoff`` without aliasing. Plan construction
checks this condition. The spherical cutoff is intentionally the same as the
direct reciprocal evaluator, which permits mode-for-mode comparisons.

Backend interface
-----------------

The particle-mesh templates depend on ``libewald::HostFftBackend``, not on
FFTW. A host backend supplies a complex buffer type and a reusable batched 3D
transform plan. ``libewald::FftwBackend<>`` is the first adapter. Other CPU FFT
libraries can implement the same contract without changing the particle-mesh
algorithm.

GPU support also requires device implementations of source assignment,
spectral operator application, and result interpolation. It will therefore be
a separate particle-mesh execution path that can use a cuFFT adapter, rather
than a transform-only substitution in the current host loop.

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
