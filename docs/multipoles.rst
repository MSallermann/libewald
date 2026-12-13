Multipoles and their representations
====================================

A multipole describes a spatial moment of a localized source distribution about
a chosen origin. Its **rank** is the number of Cartesian indices: a charge is
rank zero, a dipole rank one, and a quadrupole rank two. This meaning of rank is
different from matrix rank.

For example, charges :math:`q_j` at offsets :math:`\mathbf u_j` from that origin
have the raw Cartesian moments

.. math::

   M^{(0)}=\sum_j q_j,\qquad
   M^{(1)}_a=\sum_j q_j u_{j,a},\qquad
   M^{(2)}_{ab}=\sum_j q_j u_{j,a}u_{j,b}.

Here :math:`a,b` each denote one of :math:`x,y,z`; :math:`j` labels charges.
These formulas explain the tensor structure. They do not prescribe the
normalization of moments supplied by a force field. In particular, quadrupole
definitions can subtract traces and include numerical prefactors. Source
normalization, origin, and the coupling to the interaction must agree with the
application's convention. libewald does not infer that convention from an array.

A **representation** specifies which numbers describe a moment and how those
numbers reconstruct its tensor. Changing representation can either preserve
all information or project onto a smaller class of tensors. This distinction
matters when choosing between libewald's three multipole kernels.

Full and packed Cartesian tensors
---------------------------------

A full rank-:math:`l` Cartesian array stores :math:`3^l` entries. Moments built
from products of coordinates are fully symmetric: permuting their indices
does not change their value. At rank two, for example,
:math:`M_{xy}=M_{yx}`. A packed symmetric array stores one value for each
unordered index tuple. At rank two its order is

.. math::

   (M_{xx},M_{xy},M_{xz},M_{yy},M_{yz},M_{zz}).

At arbitrary rank, tuples are sorted lexicographically with :math:`x<y<z`.
The number of entries is :math:`\binom{l+2}{2}`. Packing is lossless for a
symmetric tensor, including its traces. ``pack_symmetric`` assumes symmetry
and selects these entries; it does not average or check index permutations.
``expand_symmetric`` restores the full array.

Packing changes how a contraction is evaluated. For two symmetric rank-two
tensors :math:`A` and :math:`M`, the full sum is

.. math::

   A:M=\sum_{a,b}A_{ab}M_{ab}
   =A_{xx}M_{xx}+A_{yy}M_{yy}+A_{zz}M_{zz}
    +2(A_{xy}M_{xy}+A_{xz}M_{xz}+A_{yz}M_{yz}).

The colon denotes summation over all tensor indices. A component containing
:math:`n_x,n_y,n_z` occurrences of each axis occurs
:math:`l!/(n_x!n_y!n_z!)` times in that sum. Packed sources contain ordinary
entries without these factors. libewald's packed operators include the source
factors, so callers must not multiply the source values by them again.
Contractions of output fields with target moments must also account for their
own index multiplicities.

Traces and the part tesseral coefficients describe
--------------------------------------------------

At rank two, the trace is :math:`\operatorname{tr}M=M_{xx}+M_{yy}+M_{zz}`.
Every symmetric rank-two tensor can be separated into

.. math::

   M_{ab}=Q_{ab}+\frac{\operatorname{tr}M}{3}\delta_{ab},\qquad
   \sum_a Q_{aa}=0.

Here :math:`\delta_{ab}` is one when the indices agree and zero otherwise.
The tensor :math:`Q` is the **symmetric traceless** part. It has five independent
components, while the trace supplies the sixth. At higher rank, tracelessness
means that summing over any pair of equal indices gives zero. Symmetric
traceless rank-:math:`l` tensors have :math:`2l+1` independent components.

The tesseral representation used by libewald stores coordinates in a real
basis of this symmetric traceless space. It therefore changes the basis
**and**, for a general symmetric input, removes trace information. The name
"tesseral" here denotes the complete real spherical basis, including its
axisymmetric and sectorial members.

.. list-table:: Number of stored source values
   :header-rows: 1

   * - Rank
     - Full Cartesian
     - Packed symmetric
     - Tesseral (symmetric traceless)
   * - 0: charge
     - 1
     - 1
     - 1
   * - 1: dipole
     - 3
     - 3
     - 3
   * - 2: quadrupole
     - 9
     - 6
     - 5
   * - 3: octupole
     - 27
     - 10
     - 7
   * - 4: hexadecapole
     - 81
     - 15
     - 9

Why spherical harmonics enter
-----------------------------

A symmetric rank-:math:`l` tensor :math:`B` defines a polynomial

.. math::

   h_B(\mathbf r)=\sum_{a_1,\ldots,a_l}
      B_{a_1\ldots a_l}r_{a_1}\cdots r_{a_l}.

Here :math:`\mathbf r=(x,y,z)` is an argument used to describe the basis,
not a particle position that must be supplied to a conversion function.
Every term has degree :math:`l`. For :math:`l\geq2`, taking the Laplacian
:math:`\nabla^2=\partial_x^2+\partial_y^2+\partial_z^2` gives

.. math::

   \nabla^2h_B=l(l-1)\sum_{a,a_3,\ldots,a_l}
        B_{aa a_3\ldots a_l}r_{a_3}\cdots r_{a_l}.

Thus a traceless tensor gives a **harmonic polynomial**, meaning one whose
Laplacian vanishes. Restricting such a polynomial to the unit sphere gives a
spherical harmonic of degree :math:`l`. Real spherical harmonics use real
cosine and sine angular functions in place of complex exponentials [1]_.
This is the connection between Cartesian traceless tensors and the tesseral
basis; neither describes an additional physical interaction.

The basis used by libewald
--------------------------

Let :math:`\lambda` label a real basis member in the order

.. math::

   \lambda=0,1c,1s,2c,2s,\ldots,lc,ls.

The integer :math:`m=0,\ldots,l` labels the angular dependence; :math:`c` and
:math:`s` mean cosine and sine. Each basis tensor :math:`B^{(l\lambda)}` is
symmetric and traceless. libewald normalizes these tensors by the **full
Cartesian tensor inner product**:

.. math::

   B^{(l\lambda)}:B^{(l\mu)}=\delta_{\lambda\mu}.

For a symmetric traceless moment :math:`Q`, its tesseral coefficients and
reconstruction are consequently

.. math::

   q_{l\lambda}=B^{(l\lambda)}:Q,\qquad
   Q=\sum_\lambda q_{l\lambda}B^{(l\lambda)}.

The coefficients :math:`q_{l\lambda}` are source components, not values of the
basis polynomials at a particle. With this normalization,
:math:`Q:T=\sum_\lambda q_{l\lambda}t_{l\lambda}` for two symmetric traceless
tensors of the same rank and their tesseral coefficients.

At rank zero the basis is the scalar 1. At rank one, the polynomials are
:math:`z,x,y`, so a Cartesian dipole becomes
:math:`(\mu_z,\mu_x,\mu_y)`. At rank two the complete basis is:

.. list-table:: Rank-two basis and conversion of a symmetric tensor
   :header-rows: 1
   :widths: 10 45 45

   * - Slot
     - Polynomial :math:`h_B(\mathbf r)=\sum_{a,b}B_{ab}r_ar_b`
     - Coefficient :math:`q_{2\lambda}=B:M`
   * - :math:`0`
     - :math:`(2z^2-x^2-y^2)/\sqrt6`
     - :math:`(2M_{zz}-M_{xx}-M_{yy})/\sqrt6`
   * - :math:`1c`
     - :math:`\sqrt2xz`
     - :math:`\sqrt2M_{xz}`
   * - :math:`1s`
     - :math:`\sqrt2yz`
     - :math:`\sqrt2M_{yz}`
   * - :math:`2c`
     - :math:`(x^2-y^2)/\sqrt2`
     - :math:`(M_{xx}-M_{yy})/\sqrt2`
   * - :math:`2s`
     - :math:`\sqrt2xy`
     - :math:`\sqrt2M_{xy}`

For example, the :math:`1c` tensor has :math:`B_{xz}=B_{zx}=1/\sqrt2`, not
:math:`\sqrt2`; the polynomial and contraction each include both entries.
Applying the table to :math:`M=\operatorname{diag}(1,2,3)` gives
:math:`(3/\sqrt6,0,0,-1/\sqrt2,0)`. Reconstruction yields
:math:`\operatorname{diag}(-1,0,1)`: the trace part has been removed.

Definition for arbitrary rank
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following fixes the higher-rank signs and scaling without requiring a
separate table for every rank. Write :math:`r=\sqrt{x^2+y^2+z^2}` and define
the Legendre polynomial by

.. math::

   P_l(t)=\frac{1}{2^l l!}\frac{d^l}{dt^l}(t^2-1)^l.

For :math:`0\leq m\leq l`, form

.. math::

   H_{lm}(x,y,z)=(x+iy)^m r^{l-m}
       \left.\frac{d^mP_l(t)}{dt^m}\right|_{t=z/r},\qquad i^2=-1.

Although this expression uses :math:`r` in a denominator, it expands to a
homogeneous polynomial. Use that polynomial also at the origin. Its real part
is the raw :math:`mc` polynomial and its imaginary part the raw :math:`ms`
polynomial; for :math:`m=0` retain just the real part. There is no additional
:math:`(-1)^m` (Condon--Shortley) phase. On a sphere, :math:`x+iy` contributes
:math:`\exp(im\varphi)`, where :math:`\varphi` is the azimuthal angle; this
explains the cosine/sine labels.

For either real member at a given :math:`m`, divide the raw polynomial by
:math:`N_{lm}`, where

.. math::

   N_{lm}^2=\frac{(2l)!}{2^l(l!)^2}\frac{(l+m)!}{(l-m)!}
       \begin{cases}1,&m=0,\\[2pt]1/2,&m>0.\end{cases}

The resulting polynomial is :math:`h_{B^{(l\lambda)}}`. To recover an individual
symmetric tensor entry from a monomial coefficient, divide that coefficient by
its permutation multiplicity :math:`l!/(n_x!n_y!n_z!)`. This is the construction
implemented in ``multipole_conversion.hpp``. In particular, its tensor norm is
one; it does **not** use unit normalization of a spherical surface integral.
External spherical-multipole data must be converted to this ordering, phase,
and normalization before use.

Choosing a representation in an application
-------------------------------------------

``CartesianMultipoleKernel`` uses full Cartesian source arrays.
``SymmetricMultipoleKernel`` preserves a symmetric source, including its traces,
in packed storage. ``TesseralMultipoleKernel`` takes the coefficients defined
above. In C++, ``multipole::pack_tesseral`` projects a full Cartesian tensor
onto this basis, and ``expand_tesseral`` reconstructs its symmetric traceless
part. It is an exact round trip only for a symmetric traceless input.

For Coulomb interactions away from the source, :math:`\nabla^2(1/r)=0` can make
trace terms vanish in particular contractions. This does not justify discarding
traces for a general kernel: the separate Ewald terms and damped interactions
need not be harmonic. Choose a representation consistent with the moments and
interaction your model defines.

Source and result representations are separate choices. Both symmetric and
tesseral kernels return **packed symmetric Cartesian** fields and spatial
derivatives. They do not project their results onto the tesseral basis. Read
:doc:`kernels` for result layouts and derivative bundles, :doc:`tensors` for C++
storage types, and :doc:`observables` for the physical contractions.

References
----------

.. [1] NIST Digital Library of Mathematical Functions, Section 14.30,
   "Spherical and Spheroidal Harmonics," definitions and properties of real
   and complex spherical harmonics. https://dlmf.nist.gov/14.30
   The tensor normalization and ordering above specify libewald's convention.
