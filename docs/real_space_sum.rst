Real-space contribution
=======================

The real-space contribution is selected from a prepared plan with
``EwaldStage::real_space``. The same call works for direct Ewald and PME.

.. code-block:: cpp

   #include <libewald/ewald/evaluation.hpp>

   using Kernel = libewald::CoulombPotentialKernel<>;
   libewald::OpenMPExecutor executor{4};
   std::vector<libewald::FieldKernel<>> kernels{Kernel{0.7}};
   libewald::PreparedPlan plan(
       cell, libewald::EwaldCutoffs<>{6.0, 8.0}, kernels, executor);
   auto workspace = plan.make_workspace(executor);
   libewald::TensorField<double> field(positions.size());
   libewald::FieldOutput<double> output{field.view(), context};
   libewald::AllPairsNeighborList neighbors(positions.size());

   plan.evaluate_into(positions.view(), sources.view(),
                      std::span<const libewald::FieldOutput<double>>(&output, 1),
                      workspace, libewald::EvaluationNeighbors{neighbors}, executor,
                      libewald::EwaldStage::real_space);

``VerletNeighborList`` or a caller-owned ``NeighborListView`` can replace the
all-pairs list. The neighbor rows contain candidate source indices; libewald
still applies the periodic-image and cutoff checks. The plan performs no
implicit neighbor-list rebuild.

For a complete evaluation, use the default ``EwaldStage::complete``. It adds
the real-space, reciprocal-space, self-correction, and zero-mode terms in one
call. The real-space implementation is shared by direct and particle-mesh
plans.

Mathematically, for target ``i`` the term is

.. math::

   y_i^{\mathrm{real}} = \sum_j \sum_{\mathbf n}'
   T_{\mathrm{sr}}(\mathbf r_i-\mathbf r_j+A\mathbf n)s_j.

The prime excludes the central self interaction, while noncentral periodic
images of the same particle remain included.
