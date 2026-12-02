Zero mode
=========

The reciprocal zero mode is the :math:`\mathbf k=0` term of the Fourier sum.
It is spatially uniform because it has no position-dependent phase.
``libewald::reciprocal_space_sum`` leaves this term out of its nonzero-vector
loop, and ``libewald::zero_mode`` evaluates it separately and returns the same
result for every particle. Separating the term does not imply that it vanishes
or should be discarded.

If the long-range kernel is integrable, its Fourier transform can have the
finite value

.. math::

   \widetilde T_\mathrm{lr}(0)
   = \int_{\mathbb R^3} T_\mathrm{lr}(\mathbf r)\,d\mathbf r.

In that case the ordinary zero-mode contribution is

.. math::

   y_i^\mathrm{zero}
   = \frac{1}{V}\widetilde T_\mathrm{lr}(0):S(0),
   \qquad S(0)=\sum_j s_j.

The kernel's ``zero_mode`` method should return this finite contribution. Its
context will typically contain the total source :math:`S(0)` and cell volume.
If the Fourier transform vanishes at the origin, the method returns zero.

For kernels whose zero mode is singular or conditionally convergent, the same
method expresses the chosen regularization or boundary convention. Coulomb and
dipole interactions fall into this category.

The required context is declared by the kernel. For the dipole--dipole kernel,
it contains the total dipole, cell volume, and exterior relative permittivity:

.. code-block:: cpp

   #include <libewald/kernels/dipole_dipole.hpp>
   #include <libewald/zero_mode.hpp>

   libewald::DipoleDipoleKernel kernel(0.7);
   libewald::DipoleDipoleKernel::zero_mode_context_type context;
   context.total_dipole(0) = 1.0;
   context.volume = cell.volume();
   context.external_permittivity = 1.0;  // Vacuum boundary.

   auto field = libewald::zero_mode(kernel, context, positions.size());

The default exterior permittivity of the dipole context is infinity, which
represents conducting boundary conditions and produces a zero contribution.
The Coulomb kernel uses an empty context and fixes the average electrostatic
potential to zero. The quadrupole reciprocal operator approaches zero as
:math:`k^2`, so its empty context returns the ordinary vanishing zero mode.

For the Yukawa kernel, the Fourier transform is finite at the origin. Its
context contains the total charge ``Q`` and cell volume, and the returned mode
is the ordinary Fourier contribution

.. math::

   y_i^\mathrm{zero}
   = \frac{4\pi}{V\kappa^2}
     \exp\left(-\frac{\kappa^2}{4\alpha^2}\right) Q.

It remains well-defined for a non-neutral cell whenever ``kappa > 0``.

Keeping the zero mode outside ``reciprocal_space_sum`` also means that
``reciprocal_space(k)`` is never called at the origin, where it may be undefined.
