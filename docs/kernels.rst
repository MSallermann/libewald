Kernel interface
================

Users provide analytical kernels as ordinary C++ value types satisfying the
``libewald::EwaldKernel`` concept. No base class or virtual dispatch is required.
Kernel parameters, including the splitting parameter, are stored in the kernel
object.

A kernel declares the coordinate, source, result, and operator types used by the
summation. It then provides four const evaluations:

.. code-block:: cpp

   struct ScalarKernel {
       using coordinate_type = libewald::Tensor<double, 3>;
       using source_type = libewald::Tensor<double>;
       using result_type = libewald::Tensor<double>;
       using real_space_operator_type = libewald::Tensor<double>;
       using reciprocal_space_operator_type =
           libewald::SplitComplexOperator<libewald::Tensor<double>>;
       using self_operator_type = libewald::Tensor<double>;

       struct zero_mode_context_type {
           source_type total_source;
       };

       real_space_operator_type real_space(
           const coordinate_type& displacement) const noexcept;

       reciprocal_space_operator_type reciprocal_space(
           const coordinate_type& wavevector) const noexcept;

       self_operator_type self() const noexcept;

       result_type zero_mode(
           const zero_mode_context_type& context) const noexcept;
   };

   static_assert(libewald::EwaldKernel<ScalarKernel>);

``real_space`` evaluates the short-range real-space operator.
``reciprocal_space`` evaluates the Fourier-transformed long-range operator.
``self`` returns the zero-displacement long-range operator used to remove each
source's self interaction. ``zero_mode`` evaluates the reciprocal
:math:`\mathbf k=0` contribution from a kernel-defined context containing the
required global data.

The operator types map ``source_type`` to ``result_type``. The contraction
operation will be introduced with the summation algorithm. The zero mode returns
``result_type`` directly because even an ordinary finite zero mode depends on a
global source sum. Singular or conditionally convergent zero modes may also
depend on boundary conditions.

A purely real reciprocal operator returns its tensor directly. A complex
operator returns ``SplitComplexOperator<TensorType>``, whose ``real`` and
``imaginary`` members represent
:math:`\widetilde T=A+iB`. The reciprocal summation combines these members
with the separately stored real and imaginary structure factors. No
``std::complex`` values are stored in the particle or reciprocal-vector loops.
Its optional Boolean template parameters declare a component identically zero,
allowing a purely imaginary operator to skip the two contractions involving
the real part.

The nonzero reciprocal-vector loop never calls ``reciprocal_space`` at the
origin. For an integrable long-range kernel, ``zero_mode`` should include the
finite term

.. math::

   \frac{1}{V}\widetilde T_\mathrm{lr}(0):\sum_j s_j.

For a kernel with a vanishing Fourier transform at the origin it returns zero.
Separating this term from the nonzero-vector loop does not mean that every
kernel excludes it from the complete Ewald sum.

Provided kernels
----------------

``libewald::CoulombChargeKernel`` implements the Gaussian split

.. math::

   \frac{1}{r}
   = \frac{\operatorname{erfc}(\alpha r)}{r}
   + \frac{\operatorname{erf}(\alpha r)}{r}.

Its reciprocal operator is

.. math::

   \widetilde T_\mathrm{lr}(k)
   = \frac{4\pi}{k^2}\exp\left(-\frac{k^2}{4\alpha^2}\right),

and its zero mode fixes the average potential to zero. A neutral periodic cell
or a separately defined neutralizing background is required.

``libewald::DipoleDipoleKernel`` uses

.. math::

   T_{ij}(\mathbf r)
   = \partial_i\partial_j\frac{1}{r}
   = \frac{3r_i r_j}{r^5} - \frac{\delta_{ij}}{r^3}.

Its real-space operator differentiates the short-range Coulomb kernel twice.
The zero-mode context supports spherical boundaries with an exterior relative
permittivity. The default infinite permittivity represents conducting, or
tin-foil, boundaries; a value of one represents vacuum.

``libewald::DipoleFieldKernel<DerivativeOrder>`` extends this operator to
spatial derivatives of the dipole field:

.. math::

   T_{i a_1\ldots a_m j}(\mathbf r)
   = \partial_i\partial_{a_1}\cdots\partial_{a_m}\partial_j\frac{1}{r}.

The final index contracts with the dipole. ``DipoleFieldKernel<0>`` returns
the electric field, ``DipoleFieldKernel<1>`` returns its rank-two gradient,
and higher compile-time orders add further result axes. The named
``DipoleFieldGradientKernel`` alias denotes order one. Odd total derivative
ranks use an imaginary reciprocal operator, contributing the required factor
of :math:`i\mathbf k` for each additional derivative. Field derivatives have
a zero reciprocal zero mode because the dipole boundary field is uniform, so
positive derivative orders use an empty zero-mode context.

``libewald::QuadrupoleQuadrupoleKernel`` is the rank-four derivative

.. math::

   T_{ijkl}(\mathbf r)
   = \partial_i\partial_j\partial_k\partial_l\frac{1}{r}.

It maps a Cartesian rank-two quadrupole to a rank-two field gradient. The
kernel contains no convention-dependent quadrupole normalization factor. Its
reciprocal operator vanishes as :math:`k^2` at the origin, so its zero mode is
zero. ``validation/validate_quadrupole.py`` checks the complete periodic sum
against centered finite differences of dipole Ewald sums.

``libewald::YukawaChargeKernel`` implements the screened Coulomb interaction

.. math::

   T(r) = \frac{e^{-\kappa r}}{r}, \qquad \kappa > 0.

Its reciprocal long-range operator is

.. math::

   \widetilde T_\mathrm{lr}(k)
   = \frac{4\pi}{k^2+\kappa^2}
     \exp\left[-\frac{k^2+\kappa^2}{4\alpha^2}\right].

Because the screened interaction is integrable, its reciprocal zero mode is
finite and must be included. The zero-mode context contains the total charge
and cell volume. No neutrality or external-boundary convention is required for
``\kappa > 0``.

The absolute convergence also gives a direct validation route: sum
``exp(-kappa * r) / r`` over successively larger spheres of real-space images
and compare the converged value with the complete Ewald result. The C++ test
suite performs this comparison with a non-neutral cell, which makes omission
of the finite zero mode readily visible.
