CUDA backend
============

CUDA uses the same prepared C++ workflow as the CPU. Select
``CudaExecutor`` for execution, ``CufftBackend`` for PME, and use views into
device-accessible storage.

.. code-block:: cpp

   #include <libewald/execution/cuda.hpp>
   #include <libewald/backends/cufft.hpp>
   #include <libewald/ewald/evaluation.hpp>

   using Real = float;
   using Interpolation = libewald::DynamicBSplineInterpolation<Real>;
   libewald::CudaExecutor executor{0};
   using FieldKernel =
       libewald::FieldKernel<Real, libewald::CudaExecutor, Interpolation>;
   std::vector<FieldKernel> kernels{
       FieldKernel{libewald::CoulombPotentialKernel<Real>{Real{0.7}}}};
   libewald::PreparedPlan plan(
       cell,
       libewald::ParticleMeshParameters<Real>{{32, 32, 32}, {Real{6}, Real{8}}},
       kernels, libewald::CufftBackend<Real>{}, Interpolation{4}, executor);
   auto workspace = plan.make_workspace(executor);

   // positions_device, sources_device and field_device are caller-owned.
   libewald::TensorFieldView<const Real, 3> positions(positions_device, count);
   libewald::TensorFieldView<const Real> sources(sources_device, count);
   libewald::TensorFieldView<Real> field(field_device, count);
   libewald::FieldOutput<Real> output{field, context};
   libewald::EvaluationNeighbors neighbors{neighbor_list.view()};
   plan.evaluate_into(positions, sources,
                      std::span<const libewald::FieldOutput<Real>>(&output, 1),
                      workspace, neighbors, executor);
   executor.synchronize();

Uploads, downloads, stream ownership, and synchronization remain explicit. A
plan does not retain an executor or stream. Keep input, output, context, plan,
workspace, and neighbor storage alive until queued work completes. Each
concurrent evaluation needs its own workspace and output fields.

The same call with ``EwaldCutoffs`` selects direct Ewald and does not require an
FFT backend. The real-space, reciprocal, self-correction, zero-mode, and mesh
tasks are compiled for the concrete kernel; runtime dispatch occurs once at
the field boundary rather than inside particle-pair loops.
