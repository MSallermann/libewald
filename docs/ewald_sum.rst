Complete Ewald sum
==================

``libewald::ewald_sum`` combines the real-space sum, nonzero reciprocal-space
sum, self correction, and reciprocal zero mode:

.. math::

   y_i = y_i^\mathrm{real} + y_i^\mathrm{reciprocal}
       + y_i^\mathrm{self} + y_i^\mathrm{zero}.

.. code-block:: cpp

   #include <libewald/ewald.hpp>
   #include <libewald/kernels/coulomb.hpp>

   libewald::CoulombChargeKernel kernel(0.7);
   libewald::CoulombChargeKernel::zero_mode_context_type zero_mode_context;

   auto potential = libewald::ewald_sum(
       cell,
       kernel,
       positions,
       charges,
       libewald::EwaldCutoffs{
           .real_space = 6.0,
           .reciprocal_space = 8.0,
       },
       zero_mode_context);

The zero-mode context is kernel-specific. It must describe the same cell and
sources passed to ``ewald_sum``. For example, the dipole--dipole context needs
the total dipole and cell volume in addition to the chosen exterior
permittivity.

Both input fields may be owning ``TensorField`` objects or strided
``TensorFieldView`` objects. The result is an owning ``TensorField``.

The current implementation evaluates both sums directly. The cutoffs determine
which real and reciprocal lattice vectors are included; cutoff selection and
error estimation remain the caller's responsibility.
