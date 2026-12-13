Zero mode
=========

The reciprocal zero mode is the :math:`\mathbf k=0` term of the Fourier sum.
It is spatially uniform because it has no position-dependent phase.
``libewald::PreparedPlan`` leaves this term out of its nonzero-vector
loop, and ``libewald::zero_mode_into`` evaluates it separately and writes the
contribution at every particle. Separating the term does not imply that it
vanishes or should be discarded.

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

The kernel's ``zero_mode`` method writes this finite contribution. Its
context will typically contain the total source :math:`S(0)` and cell volume.
If the Fourier transform vanishes at the origin, the method writes zero.

For kernels whose zero mode is singular or conditionally convergent, the same
method expresses the chosen regularization or boundary convention. Coulomb and
dipole interactions fall into this category.

The required context is declared by the kernel. For the dipole field kernel,
it contains the total dipole, cell volume, and exterior relative permittivity:

.. code-block:: cpp

   #include <libewald/kernels/cartesian_multipole.hpp>
   #include <libewald/ewald/summation/zero_mode.hpp>

   libewald::CartesianMultipoleKernel<1, 1> kernel(0.7);
   libewald::CartesianMultipoleKernel<1, 1>::zero_mode_context_type context;
   context.total_dipole(0) = 1.0;
   context.volume = cell.volume();
   context.external_permittivity = 1.0;  // Vacuum boundary.

   libewald::TensorField<double, 3> field(positions.size());
   libewald::OpenMPExecutor executor;
   libewald::zero_mode_into(kernel, context, positions.view(), field.view(), executor);

The example returns the boundary **potential gradient**, whose negative is
the electric field. With total dipole M and exterior permittivity epsilon,
let C = 4*pi/((2*epsilon+1)*volume). The order-zero multipole kernel returns
the linear boundary potential C M·r and order one returns C M. Orders two
and above vanish. Infinite exterior permittivity gives zero for every order.

All kernels use ``zero_mode(context, position, output)``. The summation helper
always accepts positions, including for uniform fields. A kernel's
``zero_mode_is_uniform()`` query selects evaluation once at the origin followed
by broadcasting, or evaluation separately at each target. There is no
position-free overload. The origin fixes the additive constant of this boundary
potential. Charge sources use ``sum(q_i*r_i)`` as the total dipole; dipole
sources use the sum of their Cartesian moments. Higher source ranks retain
the built-in zero boundary convention. ``CoulombPotentialKernel`` instead
uses its separate convention of a zero scalar zero mode.

For the Yukawa kernel, the Fourier transform is finite at the origin. Its
context contains the total charge ``Q`` and cell volume, and the returned mode
is the ordinary Fourier contribution

.. math::

   y_i^\mathrm{zero}
   = \frac{4\pi}{V\kappa^2}
     \exp\left(-\frac{\kappa^2}{4\alpha^2}\right) Q.

It remains well-defined for a non-neutral cell whenever ``kappa > 0``.

Keeping this contribution separate from the nonzero reciprocal modes means that
``reciprocal_space(k)`` is never called at the origin, where it may be undefined.

``zero_mode_into`` accepts a CUDA executor and a device output view as well.
For a uniform result, the kernel evaluates the host context once, and a device
loop broadcasts the resulting tensor. Otherwise, a device loop evaluates the
zero mode at each device-resident target position using a copy of the context. No particle data is downloaded to construct
that context. The complete ``PreparedPlan`` already includes this contribution;
do not add it a second time.
