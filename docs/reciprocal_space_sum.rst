Reciprocal-space summation
============================

``libewald::reciprocal_space_sum`` evaluates the nonzero reciprocal-space
contribution for every particle. Positions are Cartesian coordinates, and each
position has one source tensor of the type declared by the kernel.

.. code-block:: cpp

   #include <libewald/kernels/coulomb_potential.hpp>
   #include <libewald/summation/reciprocal_space.hpp>

   libewald::CoulombPotentialKernel<> kernel(0.7);
   libewald::TensorField<double, 3> positions(2);
   libewald::TensorField<double> charges(2);

   positions(1, 0) = 1.0;
   charges(0) = 1.0;
   charges(1) = -1.0;

   auto potential =
       libewald::reciprocal_space_sum(cell, kernel, positions, charges, 8.0);

The cutoff is the maximum reciprocal-vector norm. The function includes the
``1 / cell.volume()`` normalization and visits every nonzero reciprocal lattice
vector inside that sphere.

The real and imaginary parts of each structure factor are stored in separate
real tensors. This avoids ``std::complex`` storage while retaining the phase
information needed to evaluate the result at each particle. Trigonometric
values are cached once per particle and reciprocal vector.

Kernels may also return ``SplitComplexOperator<T>``. For
:math:`\widetilde T=A+iB` and :math:`S=C+iD`, the implementation forms

.. math::

   M_\mathrm{real}=A:C-B:D,
   \qquad
   M_\mathrm{imag}=A:D+B:C,

using real tensor contractions. Kernels with a real reciprocal operator keep
the shorter two-contraction path. A split operator declared as purely real or
purely imaginary also needs only two contractions.

The implementation evaluates the real part of the usual complex expression

.. math::

   \frac{1}{V}\operatorname{Re}\sum_{\mathbf k\ne 0}
   e^{i\mathbf k\cdot\mathbf r_i}
   \widetilde T_\mathrm{lr}(\mathbf k):S(\mathbf k).

Expanding this real part produces the cosine and sine operations used by the
implementation.

Both owning ``TensorField`` objects and strided ``TensorFieldView`` objects are
accepted. The returned results form an owning ``TensorField``. The zero mode
and self correction are separate terms and are not included. A finite zero mode
still belongs in the complete Ewald sum and is evaluated through
``libewald::zero_mode_into``.
