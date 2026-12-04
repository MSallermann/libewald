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

   if (neighbors.needs_rebuild(plan.cell(), positions, plan.real_space_cutoff())) {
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
