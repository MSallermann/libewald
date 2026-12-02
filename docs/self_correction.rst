Self correction
===============

The reciprocal-space contribution includes each particle's interaction with
its own smooth long-range field. ``libewald::self_correction`` returns the term
that removes this interaction:

.. math::

   y_i^{\mathrm{self}} = -T_\mathrm{lr}(0):s_i.

The kernel's ``self()`` method returns the analytical operator
``T_lr(0)``. The subtraction is performed by ``self_correction``.

.. code-block:: cpp

   #include <libewald/kernels/coulomb.hpp>
   #include <libewald/self_correction.hpp>

   libewald::CoulombChargeKernel kernel(0.7);
   libewald::TensorField<double> charges(2);
   charges(0) = 1.0;
   charges(1) = -1.0;

   auto correction = libewald::self_correction(kernel, charges);

Both owning ``TensorField`` objects and strided ``TensorFieldView`` objects are
accepted. The returned corrections form an owning ``TensorField`` and are
intended to be added to the real-space and reciprocal-space contributions.
