Self correction
===============

The reciprocal-space contribution includes each particle's interaction with
its own smooth long-range field. ``libewald::self_correction_into`` writes the
term that removes this interaction:

.. math::

   y_i^{\mathrm{self}} = -T_\mathrm{lr}(0):s_i.

The kernel's ``prepare_self()`` method returns a map representing
``T_lr(0)``, with ``apply(source)`` returning the self field. The subtraction is performed by ``self_correction_into``.

.. code-block:: cpp

   #include <libewald/kernels/coulomb_potential.hpp>
   #include <libewald/ewald/summation/self_correction.hpp>

   libewald::CoulombPotentialKernel<> kernel(0.7);
   libewald::TensorField<double> charges(2);
   charges(0) = 1.0;
   charges(1) = -1.0;

   libewald::TensorField<double> correction(charges.size());
   libewald::OpenMPExecutor executor;
   libewald::self_correction_into(kernel, charges, correction.view(), executor);

Sources may be owning ``TensorField`` objects or strided ``TensorFieldView``
objects; output is a caller-owned view. With ``CudaExecutor``, both views must
address device-accessible memory. ``kernel.prepare_self()`` runs once on the host; the returned map is captured
by the device task, which calls ``apply`` for each source.
Evaluation overwrites the output and queues CUDA work without waiting.

The complete ``PreparedPlan`` applies this correction automatically, fused with
the zero-mode contribution in one particle loop. Standalone evaluation is for
inspecting or assembling individual contributions; do not apply it again to a
complete result.
