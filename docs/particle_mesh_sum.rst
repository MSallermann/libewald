Particle-mesh Ewald
===================

Particle-mesh Ewald uses the same prepared plan interface as direct Ewald. The
only additional policies are the FFT backend and the interpolation rule.

.. code-block:: cpp

   #include <libewald/backends/fftw.hpp>
   #include <libewald/ewald/evaluation.hpp>

   libewald::OpenMPExecutor executor{4};
   std::vector<libewald::FieldKernel<>> kernels{
       libewald::CoulombPotentialKernel<>{0.7}};
   libewald::ParticleMeshParameters<> parameters{
       {.x = 32, .y = 32, .z = 32}, 8.0, 6.0};
   libewald::PreparedPlan plan(
       cell, parameters, kernels, libewald::FftwBackend<>{4},
       libewald::DynamicBSplineInterpolation<>{4}, executor);
   auto workspace = plan.make_workspace(executor);

   libewald::TensorField<double> field(positions.size());
   libewald::FieldOutput<double> output{field.view(), context};
   libewald::AllPairsNeighborList neighbors(positions.size());
   plan.evaluate_into(positions.view(), sources.view(),
                      std::span<const libewald::FieldOutput<double>>(&output, 1),
                      workspace, libewald::EvaluationNeighbors{neighbors}, executor);

The plan assigns sources to the mesh, executes one forward transform, applies
the analytical reciprocal operator and interpolation correction, then executes
the inverse transform and gathers fields at particles. A runtime-sized kernel
list shares the source assignment and forward transform; all requested result
components are batched in the inverse transform.

``DynamicBSplineInterpolation`` selects the spline order at preparation time.
The static ``BSplineMeshInterpolation<Order>`` remains available when a caller
wants the order in the C++ type. ``CufftBackend`` and ``CudaExecutor`` use the
same plan and evaluation call with device-backed field views.

The grid must resolve every retained reciprocal vector. Use
``minimum_particle_mesh_grid(cell, reciprocal_cutoff)`` as a safe lower bound,
then enlarge the grid if more interpolation accuracy is required. The plan
validates the Nyquist condition during construction.

Call ``plan.update_cell`` when lattice vectors change. Finish outstanding work,
rebuild the neighbor list, and create a fresh workspace after the update.
