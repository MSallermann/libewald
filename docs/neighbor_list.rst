Real-space neighbor lists
=========================

Real-space evaluation accepts any object satisfying the
``RealSpaceNeighborList`` concept. The object reports a candidate source range
for each target particle:

.. code-block:: cpp

   struct MyNeighbors {
       std::size_t particle_count() const noexcept;
       std::span<const std::size_t> neighbors(std::size_t target) const noexcept;
   };

The indices identify source particles. Periodic image enumeration and the exact
real-space cutoff remain in libewald, so a provider does not need to encode
periodic images. Candidate ranges must not contain duplicate source indices.

Use ``AllPairsNeighborList`` for an unfiltered direct calculation. For repeated
evaluations, the built-in ``VerletNeighborList`` can be prepared once and
passed to the ``*_into`` APIs:

.. code-block:: cpp

   libewald::VerletNeighborList<> neighbors;
   libewald::OpenMPExecutor executor;
   neighbors.rebuild(plan.cell(), positions, plan.real_space_cutoff(), 0.5, executor);

   if (neighbors.needs_rebuild(plan.cell(), positions, plan.real_space_cutoff(), executor)) {
       neighbors.rebuild(plan.cell(), positions, plan.real_space_cutoff(), 0.5, executor);
   }

   libewald::evaluate_into(plan,
                            positions,
                            sources,
                            results.view(),
                            zero_mode_context,
                            ewald_workspace,
                            neighbors,
                            executor);

The Verlet list is built with ``cutoff + skin``. It remains valid while every
particle moves less than half the skin from its reference position. A changed
cell or cutoff also requires rebuilding it. Rebuilding is explicit and does
not allocate during evaluation.

CPU and CUDA storage
--------------------

``VerletNeighborList<Real, Executor>`` uses the selected executor backend for
storage, row construction, and validity checks. The default executor type is
``OpenMPExecutor``. ``view()`` returns a ``NeighborListView`` over borrowed CSR
storage. CPU direct and PME evaluators also accept that view. With CUDA, use
``VerletNeighborList<Real, CudaExecutor>`` and pass device position views to the
same ``rebuild`` and ``needs_rebuild`` methods. See :doc:`cuda` for the common
prepared real-space call site and explicit upload workflow.

Both operations receive their executor explicitly; the list stores no executor
or CUDA stream. When using different streams, order position updates before
validity checks and finish outstanding uses of the list before rebuilding it.

Neighbor rows must be full directed lists. Include self indices when periodic
self images contribute; the evaluator excludes only the central self image.
Rebuilds invalidate borrowed views. Validity checks reuse scratch and are not
safe to run concurrently on one owner; CUDA movement checks synchronize to return a
host boolean; metadata-only checks may return immediately. The centered fractional displacement check can conservatively
request a rebuild in skewed cells.
