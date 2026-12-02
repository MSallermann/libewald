FFT particle-mesh sum
=====================

``libewald::particle_mesh_reciprocal_sum`` accelerates the reciprocal-space
calculation by evaluating it on a uniform grid in fractional cell coordinates.
It is a separate path from ``libewald::reciprocal_space_sum``. The direct
implementation remains available as the reference used to validate mesh
accuracy.

The calculation has four stages:

1. Scatter every tensor source onto neighboring grid points.
2. Fourier transform each source component.
3. Apply the kernel's existing reciprocal operator at every retained mode.
4. Inverse transform each result component and gather it at the particles.

The zero mode is not included. Real-space terms, self correction, and the zero
mode are combined separately, following the same decomposition as the direct
Ewald implementation.

Using the FFTW adapter
----------------------

The transform implementation is selected explicitly when constructing a
particle-mesh plan:

.. code-block:: cpp

   #include <libewald/backends/fftw.hpp>
   #include <libewald/kernels/coulomb.hpp>
   #include <libewald/particle_mesh_sum.hpp>

   libewald::ParticleMeshPlan plan{
       cell,
       libewald::CoulombChargeKernel{0.7},
       libewald::ParticleMeshParameters{
           .grid = {.x = 32, .y = 32, .z = 32},
           .reciprocal_space_cutoff = 8.0,
       },
       libewald::FftwBackend{},
   };

   libewald::ParticleMeshWorkspace workspace{plan};
   libewald::TensorField<double> potential{positions.size()};
   libewald::particle_mesh_reciprocal_sum_into(
       plan, positions, charges, potential.view(), workspace);

Constructing the plan creates the forward and backward FFT plans and
precomputes the analytical kernel operator for every active mode. Constructing
the workspace allocates the source and result grids. Reusing both objects makes
the evaluation itself allocation-free.

The grid must be large enough to represent every integer reciprocal-lattice
index inside ``reciprocal_space_cutoff`` without aliasing. Plan construction
checks this condition. The spherical cutoff is intentionally the same as the
direct reciprocal evaluator, which permits mode-for-mode comparisons.

Backend interface
-----------------

The particle-mesh templates depend on ``libewald::HostFftBackend``, not on
FFTW. A host backend supplies a complex buffer type and a reusable batched 3D
transform plan. ``libewald::FftwBackend`` is the first adapter. Other CPU FFT
libraries can implement the same contract without changing the particle-mesh
algorithm.

GPU support also requires device implementations of source assignment,
spectral operator application, and result interpolation. It will therefore be
a separate particle-mesh execution path that can use a cuFFT adapter, rather
than a transform-only substitution in the current host loop.

Assignment accuracy
-------------------

The current implementation uses trilinear source assignment and the same
weights for interpolation. Particles exactly on grid points reproduce the
finite direct reciprocal sum up to FFT roundoff. General positions have the
expected interpolation error. Higher-order cardinal B-spline assignment and
its reciprocal-space correction are the next accuracy improvement.
