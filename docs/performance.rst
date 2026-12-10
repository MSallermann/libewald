Prepared and parallel evaluation
================================

Prepare the plan and workspace outside the timestep loop. A runtime-sized list
of ``FieldKernel`` objects shares structure factors for direct Ewald and source
assignment plus the forward FFT for PME.

.. code-block:: cpp

   using Kernel = libewald::CoulombPotentialKernel<>;
   libewald::OpenMPExecutor executor{8};
   std::vector<libewald::FieldKernel<>> kernels{Kernel{0.7}};
   libewald::PreparedPlan plan(
       cell, libewald::EwaldCutoffs<>{6.0, 8.0}, kernels, executor);
   auto workspace = plan.make_workspace(executor);
   libewald::TensorField<double> result(positions.size());
   libewald::FieldOutput<double> output{result.view(), context};
   libewald::AllPairsNeighborList neighbors(positions.size());
   plan.evaluate_into(positions.view(), sources.view(),
                      std::span<const libewald::FieldOutput<double>>(&output, 1),
                      workspace, libewald::EvaluationNeighbors{neighbors}, executor);

Evaluation does not resize caller-owned fields or allocate plan scratch. After
``update_cell``, finish outstanding work, rebuild neighbors, and make a fresh
workspace. Independent concurrent evaluations use independent workspaces.
``OpenMPExecutor`` and ``CudaExecutor`` submit the same numerical stages; CUDA
callers synchronize explicitly before reading device results.

The optional C++ benchmark uses these prepared calls and writes CSV output.
It is intentionally separate from the correctness tests because benchmark
compile time and runtime are much higher.
