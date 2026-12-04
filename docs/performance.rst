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
       }, executor};
   libewald::EwaldWorkspace<Kernel> workspace{
       plan.reciprocal_vectors().size(), executor};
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
``plan.update_cell(new_cell, executor)`` when an NPT step changes the cell; this rebuilds
those cell-dependent arrays while keeping the kernel and cutoffs. The workspace
stores split-complex field values for reciprocal modes. After a cell update,
call ``workspace.prepare(plan.reciprocal_vectors().size(), executor)`` before
evaluation. Changing particle or thread count needs no workspace resize.

``EwaldPlan<Kernel, Executor>`` and ``EwaldWorkspace<Kernel, Executor>`` use the
same executor type. With ``CudaExecutor``, all four contributions run on the
device using the same numerical tasks as the CPU. Evaluation enqueues work on
the supplied stream; call ``executor.synchronize()`` before accessing results.
The zero-mode context stays on the host. See :doc:`cuda` for buffers and transfers.

The reciprocal algorithm uses two independent row reductions: source particles
are reduced for each wavevector, and modes are reduced for each target particle.
``executor.reduce_sum`` owns the local accumulators. CPU workers use local
values; GPU warps distribute terms over lanes and combine their values with
shuffle operations. There are no per-worker output fields or atomic additions.
The CPU multi-field path shares both structure factors and projection phases.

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
uses one shared mesh with atomic updates on both OpenMP and CUDA. Clearing the
mesh costs the same amount of work regardless of thread count; there are no
per-worker grids to allocate or merge. Single-worker CPU evaluation uses ordinary
addition. Concurrent updates can change floating-point summation order, so
results agree within roundoff rather than necessarily bit for bit.
Reciprocal-mode processing, particle gather, direct Ewald, and the particle-mesh
real-space and correction stages use the configured executor. A CPU workspace
can be reused with a different OpenMP thread count without resizing. FFT scratch
remains caller-owned. FFTW plans must
be created from ``FftwBackend{executor.concurrency()}`` to use threaded
transforms.
