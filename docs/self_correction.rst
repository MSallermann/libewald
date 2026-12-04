Self correction
===============

The reciprocal-space contribution includes each particle's interaction with
its own smooth long-range field. ``libewald::self_correction_into`` writes the
term that removes this interaction:

.. math::

   y_i^{\mathrm{self}} = -T_\mathrm{lr}(0):s_i.

The kernel's ``self()`` method returns the analytical operator
``T_lr(0)``. The subtraction is performed by ``self_correction``.

.. code-block:: cpp

   #include <libewald/kernels/coulomb_potential.hpp>
   #include <libewald/summation/self_correction.hpp>

   libewald::CoulombPotentialKernel<> kernel(0.7);
   libewald::TensorField<double> charges(2);
   charges(0) = 1.0;
   charges(1) = -1.0;

   libewald::TensorField<double> correction(charges.size());
   libewald::OpenMPExecutor executor;
   libewald::self_correction_into(kernel, charges, correction.view(), executor);

Both owning ``TensorField`` objects and strided ``TensorFieldView`` objects are
accepted as sources and outputs. The caller owns the output storage, which is
intended to be added to the real-space and reciprocal-space contributions.
