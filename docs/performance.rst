Prepared and parallel evaluation
================================

Every complete evaluation uses a prepared plan, caller-owned workspace, and
output field. See :doc:`workflow` for the main API. Prepare these once:

.. code-block:: cpp

   using Kernel = libewald::CoulombPotentialKernel<>;
   libewald::OpenMPExecutor executor{8};
   libewald::EwaldPlan plan{
       cell,
       kernel,
       libewald::EwaldCutoffs<>{
           .real_space = real_space_cutoff,
           .reciprocal_space = reciprocal_space_cutoff,
       }};
   libewald::EwaldWorkspace<Kernel> workspace{
       positions.size(), executor.concurrency()};
   libewald::TensorField<double> result(positions.size());
   libewald::AllPairsNeighborList neighbors(positions.size());

   libewald::evaluate_into(
       plan,
       positions,
       sources,
       result.view(),
       zero_mode_context,
       workspace,
       neighbors,
       executor);

``evaluate_into`` overwrites the supplied output without resizing or
allocating libewald-owned storage. The plan stores reciprocal vectors and real
space translation candidates that depend on the cell and cutoffs. Call
``plan.update_cell(new_cell)`` when an NPT step changes the cell; this rebuilds
those cell-dependent arrays while keeping the kernel and cutoffs. The workspace
stores one reciprocal accumulation field per executor worker. Call
``workspace.prepare`` before evaluation if the particle or worker capacity
grows.

``SerialExecutor`` executes the same callbacks on one worker.
``OpenMPExecutor`` uses statically scheduled OpenMP loops. Its constructor takes
an optional thread count; zero uses the OpenMP runtime maximum. Do not update a
plan concurrently with an evaluation. Each concurrent evaluation needs its own
workspace and output field.

The real-space target loop, reciprocal-vector loop, reciprocal reduction, and
self and zero-mode application are parallel. Real-space image vectors are
visited directly without constructing a vector for every particle pair.

Steady-state benchmark
----------------------

The repository includes a C++ benchmark that prepares all plans, workspaces,
and output fields before timing. Build it with FFTW enabled:

.. code-block:: sh

   cmake -S . -B build -DLIBEWALD_BUILD_BENCHMARKS=ON
   cmake --build build --target benchmark_particle_mesh --parallel
   build/benchmark_particle_mesh --threads 8

The benchmark writes a CSV file. Plot it separately with
``benchmark/plot_particle_mesh.py``. ``--threads 0`` uses the OpenMP runtime
default. Meshes are selected with ``--mesh-multipliers``: each value scales the
minimum Nyquist-safe grid returned by ``minimum_particle_mesh_grid`` for that
cell and reciprocal cutoff. The cell length scales with particle count so the
benchmark keeps the average particle density fixed. Each case builds a parallel Verlet neighbor
list before timing and uses it for both the direct and particle-mesh paths; the
``--neighbor-skin`` option controls its extra radius. FFTW transforms use the
configured worker count. Particle-mesh scattering
uses one private mesh per worker and then reduces those meshes; reciprocal-mode
processing, particle gather, direct Ewald, and the particle-mesh real-space and
correction stages use the configured executor. A reusable particle-mesh
workspace must therefore be constructed with ``executor.concurrency()`` worker
meshes when it will be used with a parallel executor. FFTW plans must likewise
be created from ``FftwBackend{executor.concurrency()}`` to use threaded
transforms.
