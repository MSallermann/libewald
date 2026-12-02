Prepared and parallel evaluation
================================

The allocating ``ewald_sum`` function is convenient for occasional calls. For
repeated evaluations, construct an immutable plan, caller-owned workspace, and
output field once:

.. code-block:: cpp

   using Kernel = libewald::CoulombChargeKernel;
   libewald::OpenMPExecutor executor{8};
   libewald::EwaldPlan plan{
       cell,
       kernel,
       libewald::EwaldCutoffs{
           .real_space = real_space_cutoff,
           .reciprocal_space = reciprocal_space_cutoff,
       }};
   libewald::EwaldWorkspace<Kernel> workspace{
       positions.size(), executor.concurrency()};
   libewald::TensorField<double> result(positions.size());

   libewald::ewald_sum_into(
       plan,
       positions,
       sources,
       result.view(),
       zero_mode_context,
       workspace,
       executor);

``ewald_sum_into`` overwrites the supplied output without resizing or
allocating libewald-owned storage. The plan stores reciprocal vectors that
depend only on the cell and cutoff. The workspace stores one reciprocal
accumulation field per executor worker. Rebuild the plan when the cell, kernel
parameters, or cutoffs change, and call ``workspace.prepare`` before evaluation
if the particle or worker capacity grows.

``SerialExecutor`` executes the same callbacks on one worker.
``OpenMPExecutor`` uses statically scheduled OpenMP loops. Its constructor takes
an optional thread count; zero uses the OpenMP runtime maximum. A plan is
immutable and may be shared, while each concurrent evaluation needs its own
workspace and output field.

The real-space target loop, reciprocal-vector loop, reciprocal reduction, and
self and zero-mode application are parallel. Real-space image vectors are
visited directly without constructing a vector for every particle pair.
