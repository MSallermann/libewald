Kernel interface
================

Users provide analytical kernels as ordinary C++ value types satisfying the
``libewald::EwaldKernel`` concept. No base class or virtual dispatch is required.
Kernel parameters, including the splitting parameter, are stored in the kernel
object.

Capabilities at a glance
------------------------

This is the reference for information an application-defined kernel can supply.
The base interface does not imply support for energy, forces, or a cell virial.

.. list-table::
   :header-rows: 1
   :widths: 35 35 30

   * - Information supplied
     - Enables
     - Required by
   * - Coordinate/source/result/operator types and ``real_space``, ``reciprocal_space``, ``self``, ``zero_mode``
     - Complete direct and PME field evaluation
     - Every complete evaluation
   * - ``contract(operator, source)``
     - Custom packed/sparse operators or specialized operator application
     - Optional; ordinary tensor contraction is the default
   * - ``SplitComplexOperator`` as the reciprocal operator type
     - Operators with imaginary Fourier factors, including odd spatial derivatives
     - Kernels whose reciprocal operator is not real
   * - A second kernel returning spatial field derivatives
     - Derivative fields and subsequent translational-force contraction
     - Force calculations that need those derivatives
   * - Several kernels with identical coordinate and source types
     - Shared source assignment/FFT through ``PreparedPlan``
     - Multi-channel PME evaluation; the kernels need not be derivatives
   * - Four analytical field-strain hooks listed below
     - Cell-deformation derivatives through ordinary direct and PME plans
     - ``StrainDerivativeKernel``
   * - An energy coupling and its derivatives, supplied by the application
     - Energy, source gradients, forces, and orientation-specific torques
     - Postprocessing; these are not kernel member hooks

The prepared algorithms currently operate in three Cartesian dimensions.
Use ``Tensor<double, 3>`` for ``coordinate_type`` and real tensor values for
sources and results. A complex *operator* does not mean complex particle
sources or complex output fields. Operator application must be linear in the
source for structure factors and shared FFTs to be valid. Read-only kernel
calls must be safe to run concurrently.

The concept checks signatures, not mathematical consistency: the real,
reciprocal, self, and zero terms must describe the same split interaction.
``EwaldKernel`` alone also does not verify every algorithm's contraction and
storage requirements. Compile an ``evaluate_into`` call with your actual
source views as well as checking the concept.

Base interface
--------------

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

       constexpr auto source_shape() const noexcept { return source_type::extents; }
       constexpr auto result_shape() const noexcept { return result_type::extents; }

       void real_space(const coordinate_type& displacement,
                       libewald::TensorView<double> output) const noexcept;
       void reciprocal_space(const coordinate_type& wavevector,
           libewald::SplitComplexOperator<libewald::TensorView<double>> output) const noexcept;
       void self(libewald::TensorView<double> output) const noexcept;
       bool zero_mode_is_uniform() const noexcept;
       void zero_mode(const zero_mode_context_type& context,
                      const coordinate_type& position,
                      libewald::TensorView<double> output) const noexcept;
   };

   static_assert(libewald::EwaldKernel<ScalarKernel>);

``real_space`` evaluates the short-range real-space operator.
``reciprocal_space`` evaluates the Fourier-transformed long-range operator.
``self`` writes the zero-displacement long-range operator used to remove each
source's self interaction. ``zero_mode`` evaluates the reciprocal
:math:`\mathbf k=0` contribution from a kernel-defined context containing the
required global data and the target position.

Every kernel implements ``zero_mode_is_uniform()``. Returning true guarantees
that its zero-mode result and, when supported, its zero-mode strain response
are independent of target position for every valid context. Libewald then
evaluates the result once at the origin and broadcasts it. Returning false
selects evaluation at each target; it is always a valid conservative choice.
The query belongs to the kernel instance, so runtime kernels can select this
behavior without extra template instantiations.

All evaluation methods overwrite their destinations and return ``void``. There
are no owning-result convenience overloads. The caller allocates storage before
evaluation and supplies writable views; custom structured operators receive a
reference to their storage. Outputs must not alias inputs. Shapes and execution
memory spaces must match the kernel. Static kernels expose their compile-time
extent arrays through ``source_shape()`` and ``result_shape()``; runtime kernels
can expose runtime spans through the same methods.

For example, a scalar kernel can be evaluated without any allocation:

.. code-block:: cpp

   libewald::Tensor<double> op;
   kernel.real_space(displacement, op.view());

Static evaluators retain fixed-size local storage, compile-time component counts
and reciprocal parity specialization. Device evaluation uses device-accessible
output handles.

The operator types map ``source_type`` to ``result_type``. By default, the
summation applies them with ``libewald::contract``. A kernel can customize this
step by adding a const member with the following shape:

.. code-block:: cpp

   result_type contract(const real_space_operator_type& op,
                        const source_type& source) const noexcept;

The same member is used for reciprocal and self operators. This permits packed
or sparse operator representations and lets a kernel fuse or specialize the
contraction without changing the Ewald algorithms. The customization must
return ``result_type`` for every operator type it accepts. Since field inputs
are passed as ``TensorView`` objects, a templated member or overloads for the
relevant view types are usually the most convenient form. The zero mode writes
``result_type`` values directly because even an ordinary finite zero mode depends on a
global source sum. Singular or conditionally convergent zero modes may also
depend on boundary conditions.

A purely real reciprocal operator writes a tensor view. A complex
operator writes ``SplitComplexOperator<TensorViewType>``, whose ``real`` and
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

For a kernel with a vanishing Fourier transform at the origin it writes zero.
Separating this term from the nonzero-vector loop does not mean that every
kernel excludes it from the complete Ewald sum.

Spatial derivatives and source coupling
---------------------------------------

There is no ``gradient()`` factory, automatic differentiation, or required
inheritance relationship. Supply a separate kernel whose ``result_type`` has
the desired derivative axes and whose four contributions are consistent with
that derivative. The full Cartesian gradient convention used in the examples
places the spatial derivative axis last. In the Fourier convention used here,
:math:`\partial_a` acts as :math:`i k_a`; this often gives an imaginary
reciprocal operator even when the real-space operator is real.

A ``PreparedPlan`` accepts these kernels as an ordered list and
shares the source transform. Custom damping in real space must be supplied in
the derivative kernel too; libewald does not substitute a built-in derivative.

Kernel operator application ``contract`` is distinct from an energy coupling
:math:`U(s,F)`. It maps a source to a field; it does not define the derivative
of energy with respect to the source. There are no ``kernel_energy``,
``kernel_force``, or ``kernel_torque`` hooks. Apply the coupling derivatives
in your particle loop as described in :doc:`observables`.

Analytical cell derivatives
---------------------------

Wrap a kernel in ``StrainDerivativeKernel`` to evaluate its field response to
:math:`A\mapsto(I+\epsilon)A`. All nine deformation components are independent;
fractional positions, Cartesian source components, and kernel parameters stay
fixed. The result appends two axes to the base field. This operation needs no
energy coupling or multipole metadata.

The ``StrainKernel`` concept requires these const, ``noexcept`` methods:

.. code-block:: cpp

   void real_space_strain(r, a, b, output) const noexcept;
   void reciprocal_space_strain(k, a, b, output) const noexcept;
   void self_strain(a, b, output) const noexcept;
   void zero_mode_strain(context, position, a, b, output) const noexcept;

Each writes one deformation component in the corresponding **base kernel**
operator or result type. The adapter assembles the nine components and invokes
the base kernel's ``contract`` customization, if supplied. Packed operators and
split-complex Fourier operators are supported. Operator application is linear
in the sources and its rule stays fixed during deformation; any additional
cell response must be represented by the supplied derivative operators.

For a kernel depending on the cell only through displacement and wavevector:

.. math::

   K^{\mathrm{real},ab}(r) = r_b\partial_a K^{\mathrm{real}}(r),
   \qquad
   K^{\mathrm{reciprocal},ab}(k)
   = -\delta_{ab}\widetilde K(k)-k_a\partial_b\widetilde K(k).

The reciprocal hook includes the volume derivative, with the sign shown.
The ordinary evaluator still supplies the outer :math:`1/V`. Fourier phases
remain fixed because both particle positions and reciprocal vectors deform.
``self_strain`` differentiates the self operator before subtraction; do not
negate it or introduce an energy factor of one half.

``zero_mode_strain`` writes the derivative of the complete **field** zero
mode, including its volume and context dependence. Context types stay the
same as for ordinary field evaluation; custom kernels may include whatever
additional global data their derivative needs. The caller updates that context
when changing the cell. For built-in charge fields, the position-carried moment
:math:`\sum_i q_i r_i` deforms with the cell. For built-in dipole fields,
:math:`\sum_i\mu_i` stays fixed. Their volume factors change in both cases.

Coulomb potential, Yukawa, and all ``CartesianMultipoleKernel`` specializations provide
these hooks. A custom real-space interaction must supply its own matching
``real_space_strain``; the adapter never substitutes a built-in gradient.
``update_cell`` updates plan geometry, not parameters stored in a custom
kernel. If those parameters explicitly depend on the cell, prepare an updated
kernel and plan when the cell changes.

See :doc:`strain` for call sites, output shapes, and energy postprocessing.
``examples/coupled_yukawa.hpp`` provides a non-multipole example with two source
components, packed operators, and a custom contraction.

Error estimates and Python
--------------------------

Empirical convergence estimates compare evaluated fields and require no
kernel-specific error formula, ``alpha()`` accessor, or asymptotic metadata.
An application chooses the refinement sequence; see :doc:`field_convergence`.

Custom C++ kernels work through templates. Python currently binds specific
built-in kernel types; a Python callable cannot satisfy the C++ concepts.
The bound ``alpha``/``kappa`` properties describe built-in parameters, not
additional requirements of ``EwaldKernel``.

Provided kernels
----------------

``libewald::CoulombPotentialKernel<>`` implements the Gaussian split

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

``libewald::CartesianMultipoleKernel<MultipoleOrder, DerivativeOrder>``
returns derivatives of the scalar multipole potential. For source rank L and
potential derivative order D its unsplit operator is

.. math::

   K_{a_1\ldots a_D,b_1\ldots b_L}
   = (-1)^L \partial_{a_1}\cdots\partial_{a_D}
     \partial_{b_1}\cdots\partial_{b_L}(1/r).

The trailing L axes contract with the supplied moment. Its normalization,
including any factorial factors, is the caller's responsibility. The default
``physical_potential`` convention includes the sign shown above;
``raw_derivative`` omits it. Include
``<libewald/kernels/cartesian_multipole.hpp>``.

Source and result conventions are runtime options; neither adds template
instantiations. Rank, derivative order, and precision remain template arguments:

.. code-block:: cpp

   using namespace libewald;
   const MultipoleOptions options{
       .result_convention = MultipoleResultConvention::electric_field};
   SymmetricMultipoleKernel<2, 1> field(0.8, options);
   auto field_gradient = field.spatial_derivative<1>();
   SpatialDerivativeBundle<SymmetricMultipoleKernel<2, 1>, 2> bundle(field);

Here the source is a quadrupole. ``field`` returns E, ``field_gradient`` returns
its spatial gradient, and the bundle contains E and its first two derivatives.
Orders always count derivatives of the potential: selecting ``electric_field``
requires a base order of at least one and negates every result, including self,
boundary, and strain terms. It does not change shapes or packing. The sign is
included during operator construction, without a separate output traversal.

``options.source_convention`` defaults to
``MultipoleKernelConvention::physical_potential``. Set it to ``raw_derivative``
to omit the source factor (-1)^L. The result sign is independent: when both raw
source and electric-field conventions are selected, the result is the negative
raw derivative and represents a physical field only if the supplied source
moments include the omitted source factor. Derivatives and bundles inherit both
options. For single precision, write ``SymmetricMultipoleKernel<2, 1, float>``;
the former convention template argument has been removed.

.. list-table:: Multipole specializations
   :header-rows: 1

   * - C++ type
     - Result
   * - ``CartesianMultipoleKernel<0, 0>``
     - Charge potential
   * - ``CartesianMultipoleKernel<0, 1>``
     - Charge potential gradient
   * - ``CartesianMultipoleKernel<1, 0>``
     - Dipole potential
   * - ``CartesianMultipoleKernel<1, 1>``
     - Dipole potential gradient
   * - ``CartesianMultipoleKernel<2, 2>``
     - Quadrupole potential Hessian

Order zero is scalar; order D has D Cartesian result axes. The electric field
is **minus** the order-one result, and its gradient is minus the order-two
result. For example, a dipole produces

.. math::

   \phi = -\mu_b\partial_b(1/r) = \frac{\boldsymbol\mu\cdot\mathbf r}{r^3},
   \qquad E_a = -\partial_a\phi.

Odd total ranks L+D have imaginary reciprocal operators; even ranks have real
operators. ``MultipoleZeroModeContext`` specifies the total dipole, volume,
and exterior permittivity. For charges and dipoles, finite exterior
permittivity adds a linear potential and a uniform potential gradient;
orders D >= 2 have zero boundary response. Infinite permittivity gives
conducting boundaries and a vanishing boundary contribution. See :doc:`zero_mode`.

Compressed multipole representations
------------------------------------

Start with :doc:`multipoles` for the definition of a multipole, symmetry and
traces, and the complete tesseral basis convention. This section describes how
the kernels store and apply those representations.

The full Cartesian representation is useful as a reference, but it stores
redundant components for symmetric moments.  The following built-in kernels
keep their source axis compressed during real-space, reciprocal-space, self,
and contraction stages:

* ``SymmetricMultipoleKernel<M, D>`` stores
  ``binomial(M + 2, 2)`` independent components, one for each unordered
  Cartesian index tuple.  ``multipole::expand_symmetric`` and
  ``multipole::pack_symmetric`` convert between this representation and the
  full symmetric Cartesian tensor.
* ``TesseralMultipoleKernel<M, D>`` stores ``2*M + 1`` real, orthonormal,
  symmetric-traceless solid-harmonic components.  The component order is
  ``m=0, 1c, 1s, 2c, 2s, ...``.  ``multipole::expand_tesseral`` and
  ``multipole::pack_tesseral`` provide the conversion to and from the full
  Cartesian tensor.  Since traces cannot be represented by tesseral moments,
  packing an arbitrary Cartesian tensor projects it onto its symmetric-traceless
  part.

Conversion conventions
~~~~~~~~~~~~~~~~~~~~~~

Symmetric source packing selects canonical components; it neither averages
permutations nor checks symmetry. For rank two, ``pack_symmetric<2>`` selects
``xx, xy, xz, yy, yz, zz`` and does not multiply the off-diagonal entries by two.
In contrast, ``pack_symmetric_operator`` includes those source multiplicities
in its columns, so an ordinary matrix-vector contraction gives the full
Cartesian contraction. Do not apply those weights a second time.

The tesseral basis is orthonormal under the **full Cartesian tensor inner
product**, counting all permutations. It is not normalized under an unweighted
dot product of packed components. At rank one its order is ``z, x, y``.
At rank two, the first basis tensor is ``diag(-1, -1, 2)/sqrt(6)``; the
``1c`` basis has ``xz = zx = 1/sqrt(2)``. The :doc:`multipoles` guide defines the basis at arbitrary rank and lists all
five rank-two basis tensors through their polynomials.

For example, the two round trips have different meanings:

.. code-block:: cpp

   // moment is a symmetric Cartesian Tensor<double, 3, 3>.
   const auto packed = libewald::multipole::pack_symmetric<2>(moment);
   const auto restored = libewald::multipole::expand_symmetric<2>(packed);
   // restored == moment: traces are retained.

   const auto tesseral = libewald::multipole::pack_tesseral<2>(moment);
   const auto traceless = libewald::multipole::expand_tesseral<2>(tesseral);
   // traceless_ij = moment_ij - delta_ij * trace(moment) / 3.

Tesseral conversion is therefore not a lossless compression of arbitrary
symmetric moments. Both source representations use a scalar ``Tensor<Real>``
at rank zero. Source conversion functions accept strided tensor views; the
operator-packing helpers require contiguous Cartesian operator storage.

Packed fields and derivative bundles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At D=0 both kernels return scalar ``Tensor<Real>``. At D>0 they return
``SymmetricCartesianTensor<D, Real>``: one packed axis of
``binomial(D + 2, 2)`` ordinary Cartesian potential-derivative components. The
field is symmetric, but is not assumed traceless, including for tesseral
sources. Components follow lexicographic unordered Cartesian indices:
``xx, xy, xz, yy, yz, zz`` for rank two. Use
``SymmetricCartesianLayout<Rank>::from_cartesian(linear)`` to map a full
row-major Cartesian component to packed storage, or
``multipole::expand_symmetric<Rank>`` to explicitly expand it. No permutation
weights are attached to result components; a contraction over packed symmetric
indices must account for their multiplicities.

Operators pack both their field and source axes. The strain wrapper retains
this field packing and appends the two independent deformation axes, giving
shape ``(binomial(D + 2, 2), 3, 3)`` for D>0, or ``(3, 3)`` for D=0.

``SpatialDerivativeBundle<Kernel, MaxOrder>`` preserves the full field symmetry
for these kernels. Its one-dimensional result concatenates tensors of ranks
``D`` through ``D + MaxOrder``. For a base vector field and derivatives
through order four, the blocks contain ``3, 6, 10, 15, 21`` values (55 total).
``Bundle::result_layout`` names ``SymmetricDerivativeLayout<D, MaxOrder>``;
its ``offset<Order>`` locates a block, and
``component_for(base_cartesian_component, {dx, dy, dz})`` locates any Cartesian
field derivative, including permutations. ``Bundle::channel_count`` still
counts the spatial derivative factors used internally; it is not the packed
result size. Allocate outputs from ``Bundle::result_type``.

Real-space packed operators evaluate each distinct combined Cartesian derivative
once. Compile-time polynomial coefficients group equivalent index pairings,
and a compile-time index map reuses the values across field/source entries.
For example, a rank-four source and rank-five field need 55 rank-nine
Cartesian derivatives to populate 315 operator entries. Tesseral operators
reuse the same derivatives while applying their source-basis transform.

Built-in symmetric and tesseral bundles also share the radial derivatives and
coordinate powers across all requested orders. A custom kernel can opt into
this preparation protocol by declaring ``real_space_preparation_kernel`` equal
to its **exact own type**, providing
``prepare_real_space<MaxAdditionalOrder>(displacement)``, and providing
``real_space_prepared(preparation, output)`` on every derivative kernel. Preparation
must retain the complete radial law and parameters of that kernel. Without
this explicit opt-in, bundles continue to call each derivative kernel's
``real_space`` method. In particular, deriving a damped kernel from a built-in
kernel does not silently inherit its Coulomb preparation path. Custom kernels
still benefit from the optimized packed builders they call individually.

The polynomial grouping changes floating-point summation order; it does not
change truncation, damping, or the analytical derivative being evaluated.

This changes result shapes for compressed kernels with nonzero derivative
order and for their bundles. Cartesian kernels retain their existing layouts.

Both templates accept every compile-time source rank. The C and Python
built-in factories precompile ranks through the configured maximum, which is
4 by default and can be changed with
``LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER``. Applications that need a higher rank
can instantiate the C++ template directly. Include
``<libewald/kernels/multipole_conversion.hpp>`` for the conversion utilities.
The built-in factories compile spatial derivative orders through 1 by default;
set ``LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER`` to include higher orders. The C++
templates themselves remain available for any explicitly instantiated
derivative order.
The compressed operators are evaluated directly; using these kernels does not
expand every source into a ``3**M`` tensor inside the summation loops.

``libewald::YukawaChargeKernel<>`` implements the screened Coulomb interaction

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

Optional fused real-space evaluation
-----------------------------------

A kernel can avoid materializing its real-space operator without changing the
ordinary Ewald operator interface. Declare an exact-type opt-in and supply a
pair evaluator::

   using real_space_evaluation_kernel = MyKernel;

   template<class Source>
   LIBEWALD_HOST_DEVICE result_type evaluate_real_space(
       const coordinate_type& displacement, const Source& source) const noexcept;

The result must equal ``contract(real_space(displacement), source)``, including
all signs and source conventions. The source can be a strided tensor view.
Real-space summation uses this hook on CPU and CUDA, including pair observers;
self and reciprocal-space evaluation are unchanged. Without the opt-in it
constructs the operator and uses the existing contraction customization and
prepared layout. A derived kernel must opt in again explicitly, so an inherited
hook cannot silently bypass a modified pair law.

``SpatialDerivativeBundle`` provides this pair evaluator generically. It
computes and contracts each derivative order in sequence, then packs the
results. It does not keep a tuple of all derivative operators alive. There are
two further, independent levels of sharing available to derivative providers:

* Existing shared preparation: declare
  ``using real_space_preparation_kernel = MyKernel`` and implement
  ``prepare_real_space<MaxAdditionalOrder>(displacement)``. Each derivative
  kernel implements ``real_space_prepared(preparation, output)``. The
  preparation's type and contents are kernel-defined; they need not be radial
  functions or multipole data.
* Direct prepared contraction: additionally declare
  ``using real_space_contraction_kernel = MyKernel`` and implement
  ``prepare_real_space_source(source)``. Each derivative kernel implements
  ``contract_real_space_prepared(preparation, prepared_source)`` returning its
  ``result_type``. The bundle prepares geometry and source once per pair and
  contracts each order directly, without constructing its operator. The
  source preparation may simply return the source unchanged. Its result must
  remain valid for the duration of this pair evaluation.

All these hooks must be callable in the executor's execution space. They must
not throw on CUDA; on CPU, exceptions from custom contractions propagate to
the caller. A provider opting into prepared contraction promises compatible prepared
geometry and source types across all requested derivative orders. The exact-type
markers protect inherited implementations; opting in is a semantic promise,
not an automatic inference from the presence of similarly named members.
Kernels need not implement any of these optimizations to remain supported.

The built-in multipoles use prepared contraction to evaluate only unique
Cartesian derivative coefficients and contract them directly with weighted
source components. Cartesian sources are summed over permutations, preserving
nonsymmetric inputs as well. Tesseral source conversion is shared across
orders. These representation-specific choices live in the multipole kernels;
the bundle and summation dispatch do not inspect kernel families or ranks.
