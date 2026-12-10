Reciprocal-space contribution
=============================

The nonzero reciprocal contribution is selected with
``EwaldStage::reciprocal_space`` on a prepared plan. A direct plan enumerates
reciprocal lattice vectors and projects shared structure factors for each
requested field. A PME plan performs the corresponding operation on its FFT
mesh.

.. code-block:: cpp

   std::vector<libewald::FieldKernel<>> kernels{kernel};
   libewald::PreparedPlan plan(
       cell, libewald::EwaldCutoffs<>{6.0, 8.0}, kernels, executor);
   auto workspace = plan.make_workspace(executor);
   libewald::FieldOutput<double> output{field.view(), context};
   plan.evaluate_into(positions.view(), sources.view(),
                      std::span<const libewald::FieldOutput<double>>(&output, 1),
                      workspace, neighbors, executor,
                      libewald::EwaldStage::reciprocal_space);

This stage excludes real-space, self, and zero-mode terms. The default complete
stage combines all four contributions. The low-level summation headers remain
available for implementation and validation code; application code normally
uses ``PreparedPlan``.
