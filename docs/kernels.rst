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
   * - Coordinate/source/result types and ``evaluate_real_space``, ``prepare_reciprocal_space``, ``prepare_self``, ``zero_mode``
     - Complete direct and PME field evaluation
     - Every complete evaluation
   * - A prepared self map with ``apply(source)``
     - Position-independent self corrections
     - Every complete evaluation
   * - A prepared reciprocal map with ``apply(real_source, imaginary_source)``
     - Operators with imaginary Fourier factors, including odd spatial derivatives
     - Every complete evaluation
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

A kernel supplies a directly evaluated pair field and a prepared Fourier-space
linear map. Real-space and reciprocal operator tensor types are **not** required.
There is no automatic operator-building fallback.

.. code-block:: cpp

   struct MyKernel {
       using coordinate_type = libewald::Tensor<double, 3>;
       using source_type = libewald::Tensor<double, 2>;
       using result_type = libewald::Tensor<double, 2>;
       struct zero_mode_context_type { source_type total_source; };

       constexpr auto source_shape() const noexcept { return source_type::extents; }
       constexpr auto result_shape() const noexcept { return result_type::extents; }

       template<class Source>
       result_type evaluate_real_space(const coordinate_type& r,
                                       const Source& source) const;

       // A dense map is one explicit choice, not a required representation.
       using reciprocal_map = libewald::DenseReciprocalOperator<
           result_type, libewald::Tensor<double, 2, 2>>;
       reciprocal_map prepare_reciprocal_space(const coordinate_type& k) const;

       using self_map = libewald::DenseOperator<result_type, libewald::Tensor<double, 2, 2>>;
       self_map prepare_self() const noexcept;
       bool zero_mode_is_uniform() const noexcept;
       void zero_mode(const zero_mode_context_type& context,
                      const coordinate_type& position,
                      libewald::TensorView<double, 2> output) const noexcept;
   };

   static_assert(libewald::EwaldKernel<MyKernel>);

``evaluate_real_space(r, source)`` returns the short-range pair contribution,
including source contraction. The source may be a strided tensor view. Its
result must be linear in the source. A kernel can calculate this field directly
or explicitly construct an intermediate internally; the executor does not
select between implementations.

``prepare_reciprocal_space(k)`` returns a kernel-defined value with a const
``apply(source_real, source_imaginary)`` method. Application returns
``SplitComplexOperator<result_type>`` containing the real and imaginary field
coefficients. In mathematical terms, it computes

.. math::

   \widehat F(k)=\widetilde K(k)\widehat s(k).

The returned object owns its mode-dependent coefficients and must not borrow
short-lived preparation data. It need not have a default constructor. PME
prepares and stores these maps for the current cell and mesh, then reuses them
across evaluations. Direct reciprocal summation prepares a map inside its mode
evaluation, so preparation must also be device-callable for CUDA direct sums.
Mesh assignment and the outer cell-volume factor belong to the evaluator.
The zero wavevector is handled separately by ``zero_mode``.

The prepared representation need not be separable. The explicit
``DenseReciprocalOperator<Result, Operator>`` helper, in
``libewald/core/reciprocal_operator.hpp``, stores real and imaginary tensor
coefficients and applies their complex matrix product. Operator axes are result
axes followed by source axes. A custom type may instead use sparse storage,
several separable terms, or a specialized application formula. Rank-one
factorization is an optimization available only for suitable kernels, such as
the built-in multipoles; it is not part of the generic kernel contract.

.. code-block:: cpp

   auto field = kernel.evaluate_real_space(displacement, source);
   const auto fourier_map = kernel.prepare_reciprocal_space(wavevector);
   auto fourier_field = fourier_map.apply(source_real, source_imaginary);

For fixed-size tensors these returned values require no heap allocation.
Kernel calls must be safe to run concurrently. CUDA pair evaluation and map
application must be device-callable, allocation-free, and must not throw;
CPU pair exceptions propagate. Prepared maps stored on the GPU must satisfy
the execution backend's transfer requirements. ``EwaldKernel`` checks the
owned source type; compile actual evaluation calls to check supported views
and execution spaces too.

``prepare_self()`` returns a position-independent map whose const ``apply(source)``
returns ``result_type``. Preparation runs once per self-correction stage on the
host; the executor captures the map and applies it to each particle. The map
represents the positive long-range self contribution; the evaluator subtracts
it. ``DenseOperator<Result, Operator>`` and ``ZeroOperator<Result>`` in
``libewald/core/linear_operator.hpp`` are explicit storage choices. Custom maps
can use any representation with the same application signature. They need no
default constructor and must own their captured data. Preparation is ``noexcept``.

There is no kernel-level ``contract`` customization or tensor-application fallback.
Representation weights belong in each prepared map or direct evaluation.
``zero_mode(context, position, output)`` writes the evaluated zero-mode field,
returns ``void``, overwrites its destination, and is ``noexcept``.

``zero_mode_is_uniform()`` promises position independence for every valid
context, including the zero-mode strain response when supported. A true result
allows evaluation once and broadcasting; false requests per-target evaluation.
Shapes and uniformity are instance queries, not global assumptions.

Boundary corrections are exposed by a separate optional hook:
``boundary_term_is_uniform()`` and
``boundary_term(context, geometry, position, output)``. The latter receives
the prepared ``BoundaryGeometry`` (including the triclinic slab normal) and
must overwrite its result. A slab plan requires this hook; ordinary periodic
plans remain valid for kernels that do not provide it. The built-in Coulomb and
multipole kernels implement the fast 3D-vacuum slab correction. A
``SpatialDerivativeBundle`` forwards and packs this hook when every derivative
kernel in the bundle provides it, preserving the bundle's ordinary or
fully-symmetric result layout.

For an integrable long-range kernel, the zero mode includes

.. math::

   \frac{1}{V}\widetilde K_\mathrm{lr}(0):\sum_j s_j.

Conditionally convergent interactions may require a boundary convention instead.
A kernel's real, reciprocal, self, and zero terms must describe the same split
interaction; signature checking alone cannot establish that consistency.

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

Kernel field evaluation is distinct from an energy coupling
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

The ``StrainKernel`` concept requires these const methods:

.. code-block:: cpp

   result_type evaluate_real_space_strain(r, source, a, b) const;
   auto prepare_reciprocal_space_strain(k, a, b) const;
   auto prepare_self_strain(a, b) const noexcept;
   void zero_mode_strain(context, position, a, b, output) const noexcept;

Each returns one deformation component in the **base kernel** field shape.
The reciprocal and self methods prepare maps with the same ``apply`` signatures
as their ordinary counterparts. The adapter assembles nine field components;
it does not build real-space operators or invoke a kernel contraction hook.
All contributions must be linear in the sources. The maps include any
source-representation weights and explicit cell dependence.

For a kernel depending on the cell only through displacement and wavevector:

.. math::

   K^{\mathrm{real},ab}(r) = r_b\partial_a K^{\mathrm{real}}(r),
   \qquad
   K^{\mathrm{reciprocal},ab}(k)
   = -\delta_{ab}\widetilde K(k)-k_a\partial_b\widetilde K(k).

The reciprocal hook includes the volume derivative, with the sign shown.
The ordinary evaluator still supplies the outer :math:`1/V`. Fourier phases
remain fixed because both particle positions and reciprocal vectors deform.
``prepare_self_strain`` differentiates the self operator before subtraction; do not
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
``evaluate_real_space_strain``; the adapter never substitutes a built-in gradient.
``update_cell`` updates plan geometry, not parameters stored in a custom
kernel. If those parameters explicitly depend on the cell, prepare an updated
kernel and plan when the cell changes.

See :doc:`strain` for call sites, output shapes, and energy postprocessing.
``examples/coupled_yukawa.hpp`` provides a non-multipole example with two source
components, direct pair evaluation, and dense prepared maps.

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
``evaluate_real_space_prepared(preparation, source)`` on every derivative kernel. Preparation
must retain the complete radial law and parameters of that kernel. Without
this explicit opt-in, bundles continue to call each derivative kernel's
``evaluate_real_space`` method. In particular, deriving a damped kernel from a built-in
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

Shared real-space preparation
-----------------------------

Direct pair evaluation is mandatory; sharing across a derivative bundle is
optional. ``SpatialDerivativeBundle`` evaluates and packs one derivative result
at a time, without constructing a tuple of real-space operators.

A derivative provider can share geometry by declaring an exact-type marker::

   using real_space_preparation_kernel = MyKernel;

   template<std::size_t MaxAdditionalOrder>
   auto prepare_real_space(const coordinate_type& r) const;

Each derivative kernel then provides::

   template<class Preparation, class Source>
   result_type evaluate_real_space_prepared(
       const Preparation& geometry, const Source& source) const;

The bundle calls ``prepare_real_space<MaxAdditionalOrder>(r)`` once per pair.
The preparation type is kernel-defined: radial coefficients, coordinate powers,
or other common data. Nothing in the generic interface assumes multipoles.
A standalone pair evaluator may use the same path internally::

   return evaluate_real_space_prepared(prepare_real_space<0>(r), source);

To additionally share source transformations, the base kernel declares::

   using real_space_contraction_kernel = MyKernel;

   template<class Source>
   auto prepare_real_space_source(const Source& source) const;

and each derivative kernel supplies::

   template<class Preparation, class PreparedSource>
   result_type contract_real_space_prepared(
       const Preparation& geometry, const PreparedSource& source) const;

This second capability requires geometry preparation. The bundle prepares both
geometry and source once per pair, then contracts each derivative directly.
Source preparation may simply retain the source view; its result must remain
valid through that pair evaluation. Geometry and source types must be compatible
across all requested derivative orders.

The markers must name the exact kernel type. This prevents a derived kernel's
modified pair law from being bypassed by inherited optional preparation. The
required ``evaluate_real_space`` and ``prepare_reciprocal_space`` methods have
ordinary C++ inheritance rules: a derived kernel changing either mathematical
law must override the corresponding required method.

Real-space geometry preparation is pair-local because its displacement changes
as particles move. Source preparation is separate: a kernel may expose packed
source factors that remain valid for every displacement using that source.
Callers can prepare those factors once and reuse them across pair evaluations;
the source-index map described below handles repeated sources without copying
the packed representation into every pair.

Built-in multipoles contract unique Cartesian derivative coefficients with
weighted source components. Cartesian sources sum permutations, preserving
nonsymmetric inputs. Tesseral source conversion is shared across orders. These
representation-specific decisions live in the kernels.

In reciprocal space, a derivative bundle applies the base map once and
multiplies the result by the monomials :math:`(ik)^\alpha` for all requested
derivatives. This works for dense and separable base maps alike and avoids
constructing a separate Fourier operator for each derivative.

Optional real-space tiles
--------------------------------

``RealSpaceTileKernel`` (``core/real_space_tile.hpp``) adds two optional methods
without changing ``EwaldKernel``:

.. code-block:: cpp

   std::size_t preferred_real_space_tile_size() const noexcept;
   void evaluate_real_space_tile(
       const RealSpaceTile<Coordinate, Source, Result>& tile) const;

The first method returns a positive preferred number of particle pairs, not a
hardware vector width. The tile contains three scalar tensor views whose pair
axis has unit stride; component blocks can have padding. Inputs are read-only
and do not overlap the output. Use ``component(indices...)`` to borrow a
contiguous scalar span across pairs. No SIMD alignment is promised. Implementations
must accept any pair count, including zero and incomplete final tiles, and must
not throw for valid inputs. Never read or write inactive lanes.

The tile contract is executor-neutral and its scalar views are device-callable.
The current host evaluator selects tiling when these methods are available. For
each target, it packs accepted neighbors into component-major buffers, evaluates
each tile, and adds pair results in neighbor order. Filtering, periodic images,
self exclusion, strided user fields, and pair-observer semantics are shared with
the scalar path. The host evaluator allocates scratch once per worker per
evaluation and reuses it across targets. A CUDA scheduler can use the same
kernel scalar API with a device tile representation without making the full
project depend on a CUDA build.

Kernels that can cache a representation-specific source transformation may
also model ``RealSpaceSourcePreparationKernel`` and
``RealSpacePreparedTileKernel``:

.. code-block:: cpp

   using real_space_source_factors_type = PackedSource;

   void prepare_real_space_source_tile(SourceView sources,
                                       SourceFactorsView factors) const noexcept;
   void evaluate_real_space_prepared_tile(
       CoordinateView displacements,
       ConstSourceFactorsView factors,
       RealSpaceSourceIndexView source_indices,
       ResultView results) const noexcept;

``prepare_real_space_source_tile`` receives a source field and writes one
factor value per source. ``source_indices[pair]`` selects the prepared source
for each pair, so the factor field may be smaller than the pair tile. This is
useful for symmetric multipoles, which only need their packed components, and
for tesseral multipoles, where the basis transform can be performed once and
the resulting 21 rank-five coefficients reused. The preparation view and the
factor view have the same source count; only the prepared evaluation uses the
pair-to-source map.

This is an opt-in capability only. No regular host or CUDA executor selects the
prepared-source path automatically. Kernels may expose these hooks while an
executor learns how to establish useful source locality, without changing the
ordinary pair evaluation path.

Optional Highway implementations are available as ``SimdCoulombPotentialKernel<Real>``
in ``kernels/simd/coulomb_potential.hpp`` and ``SimdCartesianMultipoleKernel<M, D, Real>``,
``SimdSymmetricMultipoleKernel<M, D, Real>``, and ``SimdTesseralMultipoleKernel<M, D, Real>``
in ``kernels/simd/multipole.hpp``. Enable ``LIBEWALD_ENABLE_HIGHWAY`` and link
``libewald::simd``. Highway 1.3 or newer, including its contrib math headers, must
be installed separately. Ordinary kernels have no Highway dependency.

These implementations use Highway's static target selected by the compiler flags;
they do not yet enable runtime CPU dispatch. No architecture flags are added by
libewald. Multipole scratch storage bounds vectors to at most 512 bits, with fewer
lanes on narrower targets. Tensor and view elements remain ordinary float/double
values. Even intermediate arrays use scalar backing storage, permitting Highway
targets with sizeless vector types.

.. code-block:: cpp

   #include <libewald/kernels/simd/multipole.hpp>
   #include <libewald/ewald/spatial_derivatives.hpp>

   libewald::SimdSymmetricMultipoleKernel<5, 0, double> kernel(alpha, 32);
   // Pass kernel to evaluate_real_space_into or a host PreparedPlan as usual.
   auto gradient = kernel.spatial_derivative<1>(); // retains SIMD tiling
   libewald::SpatialDerivativeBundle<decltype(kernel), 2> bundle(kernel);
   // Passing bundle selects joint SIMD tiling automatically on the host.

Individual derivative kernels and ``SpatialDerivativeBundle`` both support
real-space tiling. A SIMD multipole
bundle shares radial derivatives, coordinate powers and source conversion across
orders, then contracts and writes one order at a time. Scalar tails also share
preparation. The bundle preserves its usual canonical derivative layout.

Custom kernels opt into joint derivative tiling through
``RealSpaceDerivativeTileKernel<Kernel, MaxOrder>``:

.. code-block:: cpp

   template <std::size_t MaxOrder, class Output>
   void evaluate_real_space_derivatives_tile(
       CoordinateConstFieldView displacements,
       SourceConstFieldView sources,
       Output output) const;

The kernel also supplies ``preferred_real_space_tile_size()``. For each native
result component of each order from zero through ``MaxOrder``, it obtains a
writable ``std::span<Real>`` with
``output.template operator()<Order>(component)``. A nonempty span covers all
input pairs. An empty span omits a redundant Cartesian permutation. The kernel
overwrites each requested component and must not retain the callback or spans.
This capability is independent of Highway, the multipole representation, and
the kernel's choice of shared preparation. The bundle exposes the ordinary
tile interface only when its base kernel provides this joint capability.

The multipole constructors accept ``(alpha, tile_size = 32, options = {})``.

The screened radial law uses a direct vector approximation of ``erfc`` for
nonnegative arguments, based on Cody's rational Chebyshev coefficients and
Highway's vector exponential. It does not compute ``1 - erf`` in the tail.
It is not a correctly rounded replacement for scalar libm; numerical error is
measured separately from speed. Partial final vectors use scalar pair evaluation
and never read inactive pairs.

The capability is independent of multipoles and does not require SIMD internally.
Custom kernels can implement the same tile method with scalar loops or another
vector library. The tile API exposes only scalar component views.

Scalar and tiled traversal share the same periodic-image selection. Cell
coordinate transforms use direct fixed-index 3x3 matrix-vector products.
Cutoff filtering compares squared distance directly against squared cutoff.


Optional reciprocal batches
-------------------------------

Prepared reciprocal maps can opt into ``BatchedReciprocalOperator`` from
``core/reciprocal_batch.hpp``. This capability belongs to the prepared map:
the kernel selects it by returning that map from ``prepare_reciprocal_space``.
It does not require the kernel to describe its formula to the evaluator.
The current ``PreparedPlan`` implementation invokes this hook on the host;
the contract is a mode-batch abstraction rather than a GPU tile interface.
Device support would use the same mathematical batching, but would need
device-callable mode views and device-owned prepared coefficients.

.. code-block:: cpp

   using source_type = /* source tensor */;
   using result_type = /* field tensor */;

   static Batch prepare_batch(std::span<const PreparedMap> maps,
                              std::span<const Real> scales);

   // On the returned Batch, with input/output spanning the complete mode set:
   void apply(std::size_t first, std::size_t count,
              TensorFieldView<const Real, 2, source_type::size> input,
              TensorFieldView<Real, 2, result_type::size> output) const;

The tensor axes select the complex part (real zero, imaginary one) and flattened
source/result component; the field axis selects the Fourier mode. Views may be
strided, including FFT grids with interleaved complex values. The immutable
batch owns its coefficients, supports arbitrary ranges and tails, and overwrites
each requested output. A zero scale disables a mode: its output must be exactly
zero regardless of its input, including NaNs. Inputs and outputs must not alias.
Preparation may allocate; application must not allocate or retain borrowed views.

Custom separable kernels can reuse the Highway backend directly, without
implementing real-space SIMD:

.. code-block:: cpp

   #include <libewald/kernels/simd/reciprocal.hpp>

   // In prepare_reciprocal_space(k), after computing the scalar factors:
   return libewald::SimdSeparableReciprocalOperator<source_type, result_type>(
       {source_weights, {field_real, field_imaginary}});

The Highway Coulomb and multipole kernels return maps with this capability.
Their batch stores source and field factors separately in component-major scalar
arrays and vectorizes across modes. Multipole derivative bundles expand the
field factors once at preparation, preserving a single source projection per
mode. The optional ``with_field`` method on this separable map preserves its
backend when replacing field factors; a custom map need only provide batching,
not separability, to satisfy ``BatchedReciprocalOperator``.

Host ``PreparedPlan`` selects these batches for both direct reciprocal maps and
PME Fourier-space multiplication. PME consumes FFT storage directly. Direct
plans reuse workspace buffers to transpose structure factors and fields into
and out of the same layout. Preparing a plan or updating its cell rebuilds the
cached coefficients; repeated evaluation reuses them.

This optimization covers application of reciprocal maps. Direct structure-factor
reductions and particle projection, mesh scatter/gather, self and zero-mode terms,
and strain wrappers keep their existing implementations. FFT computation remains
owned by the FFT backend; Highway does not replace FFTW or CUDA FFTs.
