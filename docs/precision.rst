Scalar precision
================

The C++ direct and particle-mesh paths support ``float`` and ``double``.
Geometry, kernel parameters, sources, results, intermediate accumulators,
mesh weights, and FFT buffers use the selected precision. The default is
``double``; write ``<>`` when naming a default specialization as a type.

A prepared single-precision dipole calculation looks like this:

.. code-block:: cpp

   using Real = float;
   using Kernel = libewald::CartesianMultipoleKernel<
       1, 0, libewald::MultipoleKernelConvention::physical_field, Real>;

   libewald::Tensor<Real, 3, 3> lattice;
   lattice(0, 0) = lattice(1, 1) = lattice(2, 2) = Real{6};
   libewald::PeriodicCell<Real> cell(lattice);
   Kernel kernel(Real{0.75});
   libewald::EwaldCutoffs<Real> cutoffs{
       .real_space = Real{3}, .reciprocal_space = Real{2}};
   libewald::OpenMPExecutor executor(threads);
   libewald::EwaldPlan plan(cell, kernel, cutoffs, executor);

   libewald::TensorField<Real, 3> positions(n), dipoles(n), field(n);
   // Fill positions and dipoles before evaluating.
   libewald::VerletNeighborList<Real> neighbors;
   neighbors.rebuild(cell, positions, cutoffs.real_space, Real{0.5}, executor);
   libewald::EwaldWorkspace<Kernel> workspace(plan.reciprocal_vectors().size(), executor);
   libewald::MultipoleZeroModeContext<Real> context;
   context.volume = cell.volume();  // Conducting boundary is the default.
   libewald::evaluate_into(
       plan, positions, dipoles, field.view(), context,
       workspace, neighbors, executor);

For PME, use the same precision in the FFT backend and interpolation policy:

.. code-block:: cpp

   libewald::ParticleMeshParameters<Real> parameters{
       .grid = {24, 24, 24},
       .reciprocal_space_cutoff = cutoffs.reciprocal_space,
       .real_space_cutoff = cutoffs.real_space};
   libewald::ParticleMeshPlan mesh_plan(
       cell, kernel, parameters, libewald::FftwBackend<Real>{threads},
       libewald::BSplineMeshInterpolation<4, Real>{}, executor);
   libewald::ParticleMeshWorkspace mesh_workspace(mesh_plan, executor);
   libewald::evaluate_into(
       mesh_plan, positions, dipoles, field.view(), context,
       mesh_workspace, neighbors, executor);

``CoulombPotentialKernel<Real>``, ``YukawaChargeKernel<Real>``, and
``TrilinearMeshInterpolation<Real>`` follow the same convention. Multipole
kernels take the scalar type after their order and convention arguments;
B-spline interpolation takes it after the spline order. The strain adapter
inherits its base kernel's precision. Multi-channel plans also retain this
precision when sharing structure factors or FFTs.

Custom kernels and backends
---------------------------

A kernel's precision is inferred from ``coordinate_type::value_type``.
Its coordinate, source, and result tensors must use the same floating-point
type in the summation paths. No new kernel hook is required. Matching types
are checked at compile time, including the FFT buffer and interpolation
precision; a float plan cannot silently use a double FFT buffer.

A host FFT or mesh buffer exposes ``value_type`` and returns references to
that type from ``real`` and, for complex buffers, ``imaginary``. Interpolation
policies expose ``scalar_type`` and use it for their weights and Fourier
window. FFTW dispatches to ``fftwf_*`` for float and ``fftw_*`` for double;
builds with FFTW enabled require both libraries and their threaded variants.

Accuracy and execution
----------------------

Single precision changes roundoff and can change which images or modes lie
inside a cutoff near its boundary. In particular, cancellation and higher
multipole derivatives can require double precision. Check the fields and
derivatives relevant to your application before switching precision.
Integer-bound overflow checks retain widened host arithmetic, and convergence
error diagnostics retain double or wider accumulation. These do not change
the precision of the Ewald evaluation itself.

Python bindings currently use double-precision CPU buffers. In C++, use
``CufftBackend<Real>`` with ``CudaExecutor`` for device meshes and transforms.
