Scalar precision
================

The template C++ path supports ``float`` and ``double``. Geometry, kernel
parameters, source and result tensors, interpolation, and FFT buffers use the
same scalar type. The default is ``double``.

.. code-block:: cpp

   using Real = float;
   using Kernel = libewald::CoulombPotentialKernel<Real>;
   libewald::OpenMPExecutor executor{4};
   std::vector<libewald::FieldKernel<>> kernels{Kernel{Real{0.75}}};
   libewald::PreparedPlan plan(
       cell, libewald::EwaldCutoffs<Real>{Real{3}, Real{2}}, kernels, executor);

For PME, use ``ParticleMeshParameters<Real>``, ``FftwBackend<Real>`` (or
``CufftBackend<Real>``), and an interpolation policy with ``scalar_type = Real``.
The plan checks these matches at compile time. Single precision can change
roundoff and cutoff classification near a mode boundary; validate the fields
and derivatives needed by the application before switching precision.
