Cell-deformation derivatives
================================

``StrainDerivativeKernel{kernel}`` computes the derivative of the kernel's
**field**, rather than an energy or virial. Define

.. math::

   D_{i,\ldots,ab} = \frac{\partial F_{i,\ldots}}{\partial\epsilon_{ab}},
   \qquad A'=(I+\epsilon)A,\qquad r_i'=(I+\epsilon)r_i.

Fractional positions, Cartesian source components, and kernel parameters are
held fixed. All nine components of :math:`\epsilon` are independent. Its
antisymmetric part rotates positions and the cell while leaving sources fixed;
the response need not be symmetric. For symmetric strain, symmetrize the final
two indices. The definition has no minus sign or energy factor of one half.

Prepared plans
------------------

The adapter satisfies ``EwaldKernel``. Use the usual ``PreparedPlan`` or
``PreparedPlan`` with it and call ``evaluate_into``. For a vector field,
the output is ``TensorField<double, 3, 3, 3>`` with indexing
``response(i, component, a, b)``. A scalar potential has output shape
``(N, 3, 3)``. Arbitrary tensor fields retain their original axes and append
``(3, 3)``.

To compute a vector field and its response together with a shared source FFT:

.. code-block:: cpp

   #include <libewald/ewald/evaluation.hpp>
   #include <libewald/ewald/strain.hpp>

   const auto derivative = libewald::StrainDerivativeKernel{kernel};
   std::vector<libewald::FieldKernel<>> kernels{kernel, derivative};
   libewald::PreparedPlan plan(
       cell, mesh_parameters, kernels, fft_backend,
       libewald::DynamicBSplineInterpolation<>{4}, executor);
   auto workspace = plan.make_workspace(executor);
   libewald::TensorField<double, 3> field(particle_count);
   libewald::TensorField<double, 3, 3, 3> response(particle_count);
   const libewald::FieldView<const double> p{positions.view()}, s{sources.view()};
   std::array outputs{libewald::FieldOutput<double>{field.view(), context},
                      libewald::FieldOutput<double>{response.view(), context}};
   plan.evaluate_into(p, s, outputs, workspace, neighbors, executor);

Source assignment and the forward FFT are performed once. The existing
batched inverse plan transforms all independent output components. The
adapter does not assume component symmetries or reduce the nine responses.
It uses the caller-owned output and prepared workspace without allocating
scratch buffers during evaluation.

The four analytical hooks required of a custom kernel are defined in
:doc:`kernels`. They include the self and zero-mode derivatives. In
particular, changing the cell also changes the position-carried charge dipole
moment in a charge-field boundary context. The caller supplies its current
value; the built-in charge kernel differentiates its deformation analytically.

Real-space virials from pair derivatives
--------------------------------------------

When force derivatives are already needed, use the C++ typed function
``evaluate_real_space_into`` from ``ewald/summation/real_space.hpp`` to
accumulate pair observables from the same contracted result. It evaluates
only real space; the generic strain API remains available for all stages.

An accumulator defines ``value_type``,
``accumulate(target, source, image, contracted_value, total)``, and
``store(target, total)``. The executor gives each target a value-initialized
local total, calls ``accumulate`` for each accepted image, then calls
``store`` once, including for empty rows. Store into separate per-target
buffers and reduce them with the application's existing parallel reduction.
Callbacks must not throw and must be callable in the executor's execution
space. CUDA callbacks need ``LIBEWALD_HOST_DEVICE`` and device-accessible
bindings; storage must outlive queued work.

For example, for dipoles with energy
:math:`U=-\tfrac12\sum_i\mu_i\cdot E_i`, this accumulator reuses a packed
field/gradient bundle:

.. code-block:: cpp

   using Bundle = libewald::SpatialDerivativeBundle<
       libewald::SymmetricMultipoleKernel<1, 1>, 1>;

   struct DipolePairVirial
   {
       using value_type = libewald::Tensor<double, 3, 3>;
       libewald::TensorFieldView<const double, 3> dipoles;
       libewald::TensorFieldView<double, 3, 3> virials;

       void accumulate(std::size_t target, std::size_t source,
                       const libewald::Tensor<double, 3>& image,
                       const Bundle::result_type& pair, value_type& total) const
       {
           libewald::Tensor<double, 3> force;
           for (std::size_t a = 0; a < 3; ++a)
           {
               libewald::SpatialDerivativeIndex d{a == 0, a == 1, a == 2};
               for (std::size_t c = 0; c < 3; ++c)
                   force(a) += dipoles(target, c) *
                       pair(Bundle::result_layout::component_for(c, d));
           }
           for (std::size_t i = 0; i < 3; ++i)
               for (std::size_t j = 0; j < 3; ++j)
                   total(i, j) += 0.5 * image(i) * force(j);
       }
       void store(std::size_t target, const value_type& total) const
       {
           for (std::size_t i = 0; i < 3; ++i)
               for (std::size_t j = 0; j < 3; ++j)
                   virials(target, i, j) = total(i, j);
       }
   };

   libewald::evaluate_real_space_into(
       cell, bundle, real_cutoff, positions.view(), dipoles.view(),
       bundle_results.view(), neighbors.view(), executor,
       DipolePairVirial{dipoles.view(), per_target_virials.view()},
       libewald::WriteMode::add);

``image`` is the source-to-target displacement including the entry's periodic
translation. Both directions are required in the neighbor list; half lists
are not supported. The factor one half counts each pair/image once. No factor
is applied by libewald itself, and forces on targets do not take that factor.
Nonzero self images are retained. The convention above is
:math:`W_{ij}=\tfrac12\sum r_i F_j=-\partial U/\partial\epsilon_{ji}`;
it is the transpose of the energy-response indexing used earlier on this page.
Do not replace image displacements with wrapped positions and total forces.

Input fields may be owners or views; output is a typed mutable view and may
be strided. Use an already-built Verlet/external neighbor view, or bind an
all-pairs list with ``with_translations`` before calling. ``WriteMode`` affects
only the field output; the accumulator's ``store`` determines whether its own
buffers are overwritten or added. Omitting the accumulator evaluates only
the field with no pair-observer work.

For higher multipoles, contract the appropriate derivative channels with the
target moments, including their normalization and packed-component
multiplicities. Custom real-space kernels, including Stone damping, are
used unchanged. The observer never reevaluates their operators.

To replace real-space strain in an existing batched plan, evaluate
``EwaldStage::reciprocal_space`` with ``WriteMode::overwrite``, then
``EwaldStage::self`` and ``EwaldStage::zero_mode`` with ``WriteMode::add``
for all existing outputs. Add the real-space bundle using this typed API and
combine its pair virial with the remaining strain contributions. Do not also
evaluate the plan's real-space strain stage. This preserves shared reciprocal
work and the self/boundary responses. Source deformation, polarization, and
molecular/atomic local-force corrections remain the application's responsibility.

Python
----------

.. code-block:: python

   executor = libewald.Executor(threads=4)
   kernel = libewald.MultipoleKernel(0.8, 1, 1)
   derivative = libewald.MultipoleKernel(0.8, 1, 1, strain=True)
   plan = libewald.PreparedPlan(
       cell, [kernel, derivative], real_cutoff, reciprocal_cutoff, executor,
       grid=(32, 32, 32))
   workspace = plan.make_workspace(executor)
   field = np.empty((n, 3))
   response = np.empty((n, 3, 3, 3))
   plan.evaluate_into(positions, dipoles, [field, response], workspace, executor,
                      contexts=[context, context])

These arrays contain the potential gradient and its strain response. Negate
both to obtain the electric-field quantities used below.

Omit ``grid`` for direct Ewald. Both paths share the source Fourier work across
the list. Strain axes follow all ordinary result axes.

From field response to energy response
------------------------------------------

The application defines the energy coupling and applies the chain rule. For
fixed scalar sources and :math:`U=\frac12\sum_i q_i\phi_i`, the periodic virial is

.. math::

   W_{ab}=-\frac12\sum_i q_i D_{i,ab}.

For mixed charges and dipoles with total potential and electric field,

.. math::

   U=\frac12\sum_i(q_i\phi_i-\mu_i\cdot E_i),\qquad
   W_{ab}=-\frac12\sum_i
     \left(q_i D^\phi_{i,ab}-\mu_i\cdot D^E_{i,ab}\right).

Both fields must contain all same-source and cross contributions with
consistent boundary conventions. There are no energy or multipole assumptions
inside the strain adapter. If sources or coupling parameters themselves change
with deformation, the application must include those additional chain-rule
terms.

The response with respect to individual lattice entries is recovered from
:math:`D=G A^T`, or :math:`G=D A^{-T}`, where
:math:`G_{ac}=\partial F/\partial A_{ac}` for each field component.

Example and validation
--------------------------

The mixed charge--dipole examples ``examples/dipole_observables.cpp`` and
``examples/dipole_observables.py`` compute the virial by contracting three
strain fields. They use a neutral triclinic system, fixed Cartesian dipoles,
and both conducting and vacuum spherical boundaries. With the potential
:math:`\phi^q` from ``CoulombPotentialKernel`` and electric fields
:math:`E^q,E^\mu` from the default packed-symmetric ``MultipoleKernel`` representation, the energy is

.. math::

   U = \frac12\sum_i q_i\phi_i^q
       -\sum_i\mu_i\cdot E_i^q
       -\frac12\sum_i\mu_i\cdot E_i^\mu
       +\gamma |M^q|^2,
   \qquad \gamma=\frac{2\pi}{(2\epsilon_\mathrm{ext}+1)V},
   \qquad M^q=\sum_i q_i r_i.

The cross term has no factor of one half: it is counted once using the charge
field acting on dipoles. The scalar potential kernel omits the charge surface
potential, so its surface energy is added explicitly. The vector kernels
already include the charge--dipole and dipole--dipole boundary terms through
their respective contexts :math:`M^q` and :math:`M^\mu=\sum_i\mu_i`.
For conducting boundaries :math:`\gamma=0`.

Consequently, the example computes

.. math::

   W_{ab} = -\frac12\sum_i q_i D^{\phi^q}_{i,ab}
       +\sum_i\mu_i\cdot D^{E^q}_{i,ab}
       +\frac12\sum_i\mu_i\cdot D^{E^\mu}_{i,ab}
       +\gamma\left(\delta_{ab}|M^q|^2-2M^q_aM^q_b\right).

It checks all nine components of each energy contribution against centered
energy differences at fixed fractional positions, and compares PME with
direct Ewald at the same cutoffs. Both examples share a source FFT
between the potential, electric field, and their strain responses for charges;
a separate dipole plan shares its field and response FFTs.

Run the examples with:

.. code-block:: sh

   cmake -S . -B build -DLIBEWALD_BUILD_EXAMPLES=ON
   cmake --build build --target example_dipole_observables
   ./build/example_dipole_observables
   python examples/dipole_observables.py

The Python example requires FFTW support; the C++ example runs only the direct
checks when built without it. Both fail if the numerical comparisons exceed
their tolerances. The finite-difference checks validate the derivatives of the
chosen truncated sums; they do not establish convergence of those sums.

``examples/coupled_yukawa.hpp`` defines a two-component interaction
:math:`K(r)=M e^{-\kappa r}/r` with a fixed symmetric coupling matrix.
``examples/coupled_yukawa.cpp`` demonstrates the complete field, spatial
gradient, a derivative with respect to a source component, and cell response.
It also shows the application-level energy contraction and a shared-FFT PME
call. Build and run it with:

.. code-block:: sh

   cmake -S . -B build -DLIBEWALD_BUILD_EXAMPLES=ON
   cmake --build build --target example_coupled_yukawa
   ./build/example_coupled_yukawa

For the dipole and quadrupole Python PME checks, run
``python validation/validate_particle_mesh_strain.py``. These compare every
field component against centered cell perturbations, including off-diagonal
deformations and the dipole boundary contribution.

Analytical derivatives hold the active real/reciprocal truncation sets fixed
locally. Finite-difference checks must avoid moving an image or Fourier mode
across a cutoff. The PME grid dimensions and spline order stay fixed too;
assignment weights and Fourier-window corrections then stay fixed because
fractional positions are unchanged.

Global reciprocal contractions without inverse transforms
-------------------------------------------------------------

``<libewald/ewald/reciprocal_strain.hpp>`` provides
``PreparedReciprocalStrain<Kernel, Executor, Interpolation>`` for global
observables. It contracts the strain operator with source and target spectra
and reduces directly into nine components. It never builds a reciprocal
strain-result mesh, runs an inverse transform, or interpolates strain fields.
Ordinary field and force transforms remain unchanged.

Let :math:`A_{gp}` be the existing particle-assignment stencil, and :math:`F`
the unnormalized forward FFT. Interpolation uses the same real weights, hence
is exactly :math:`A^T`. Both FFT directions are unnormalized. For real source
and target tensors,

.. math::

   E=A^T\operatorname{Re}\left[F^\dagger
       \frac{c_{\mathbf n}}{V}K(\mathbf k_{\mathbf n})FAS\right],
   \qquad \widehat S=FAS,\quad \widehat T=FAT,

   \sum_p T_p\cdot E_p
       =\operatorname{Re}\sum_{\mathbf n}\widehat T_{\mathbf n}^*
         \frac{c_{\mathbf n}}{V}K(\mathbf k_{\mathbf n})\widehat S_{\mathbf n}.

Here :math:`c_{\mathbf n}` is the existing squared inverse assignment-window
correction with the same active-mode mask. Consequently the contracted strain
response is

.. math::

   R_{ab}=\operatorname{Re}\sum_{\mathbf n}\frac{c_{\mathbf n}}{V}
       \widehat T_{\mathbf n}^* D_{ab}K(\mathbf k_{\mathbf n})
       \widehat S_{\mathbf n},\qquad
   D_{ab}K=-\delta_{ab}K-k_a\partial_{k_b}K.

The existing kernel strain hook supplies :math:`D_{ab}K`, including the volume
term and any explicit kernel response. There is **no additional mesh-size
normalization** and **no extra factor of two** for conjugate modes: the sum
visits every active mode of the full complex grid once. Split-complex kernel
application preserves imaginary operators for odd total multipole ranks.

At fixed fractional coordinates and mesh dimensions the assignment weights
are constant. The window correction depends on integer frequencies and the
mesh dimensions, so its derivative is also zero. This statement assumes fixed
Cartesian source and target tensors, fixed kernel parameters, and no modes
crossing the cutoff. Deforming moments or kernel parameters requires their
additional response; this API does not silently assume such a deformation.

After an ordinary PME evaluation, ``plan.source_spectrum(workspace)`` borrows
the retained forward coefficients. Local self/zero-mode evaluations leave
them intact. A subsequent reciprocal assignment, cell update, or workspace
destruction invalidates the borrow. Use the same stream on CUDA, or explicitly
establish ordering. A target plan with the required source tensor shape can
call ``assign_source_spectrum(positions, targets, workspace, executor)`` to
perform only adjoint assignment and a forward FFT. When targets are the same
moments already assigned by an ordinary field plan, reuse that spectrum
instead; constant component weights commute with assignment and the FFT.

For example, after preparing compatible source and target plans:

.. code-block:: cpp

   PreparedReciprocalStrain<Kernel, Executor, Interpolation> reduction(
       cell, parameters, kernel, target_weights, interpolation, executor);
   auto reduction_work = reduction.make_workspace(executor);
   // CPU output; on CUDA this pointer must address executor-accessible storage.
   Tensor<double, 3, 3> response;
   reduction.evaluate_into(source_plan.source_spectrum(source_work),
                           target_plan.source_spectrum(target_work),
                           &response, reduction_work, executor);

``target_weights`` has ``Kernel::result_type``. Packed symmetric operators
already include **source** Cartesian permutation multiplicities; place target
multiplicities in these weights exactly once. Source and target spectra must
use the preparation's interpolation policy, cell, and grid. The reduction
checks tensor component counts, grid dimensions, and cell compatibility.
Block sums use existing executor reduction facilities, with workspace storage
allocated outside the evaluation loop.

The result is :math:`R_{ab}`, not an energy-specific virial. For SCME's
field-based energy convention, each ordered source/target rank pair contributes
:math:`W_{ij}=\tfrac12 f_s f_t R_{ji}`, with
:math:`f_r=1/(2r-1)!!`. All cross-rank pairs must remain included. Self and
boundary responses, real-space pair virials, and local moment/polarizability
force corrections remain separate. The local strain-field API remains
available for particle-resolved observables and independent validation.

Combining multipole ranks before the strain contraction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For Coulomb interactions with packed symmetric multipoles,
``<libewald/ewald/multipole_reciprocal_strain.hpp>`` provides a rank-factored
alternative to separate source/target reductions:

.. code-block:: cpp

   using Reduction = PreparedMultipoleReciprocalStrain<Executor, Interpolation, 1, 2, 3, 4>;
   Reduction reduction(cell, parameters, alpha, interpolation, executor, FftTransform::real);
   auto work = reduction.make_workspace(executor);
   reduction.evaluate_into({dipole_spectrum, quadrupole_spectrum,
                            octupole_spectrum, hexadecapole_spectrum},
                           {f1, f2, f3, f4}, &response, work, executor);

Each rank is projected once into its scalar amplitude and three wavevector
derivatives. The reduction differentiates the squared magnitude of the summed
amplitude, including all ordered cross-rank terms without sixteen separate
contractions. Rank weights supply physical normalization; packed source and
target permutation multiplicities are already included. The radial law is the
Coulomb Ewald kernel with the supplied ``alpha`` and the shared PME correction.

The returned tensor differentiates the potential-based quadratic form **without**
the energy factor one half. For ``W[i,j] = -dU/d(epsilon[j,i])``, apply
``W[i,j] -= 0.5 * response(j,i)``. This differs in sign from the electric-field
kernel example above. Real-space, boundary and moment-deformation terms remain
separate. Full and native half spectra are supported on CPU and CUDA; every
spectrum must match the preparation's transform, cell, grid and assignment
policy. After ``update_cell``, recreate the workspace. Source spectra are
borrowed and never modified.

Separable multipole Fourier operators
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Prepared symmetric and tesseral multipole kernels factor the same discrete
operator into source and field polynomials. Write
``K_cs(k) = A(k) f_c(k) p_s(k)``, with the multipole sign and ``i`` phase in
``f``. Source factors ``p`` include packed permutation multiplicities (and,
for tesseral sources, the basis conversion). For one Fourier mode, define

.. math::

   P = \sum_s p_s \widehat S_s, \qquad
   Q = \sum_c \widehat T_c^* f_c, \qquad
   B = \operatorname{Re}(QP).

The contracted strain operator is

.. math::

   R_{ab} = -\delta_{ab} A B
      - k_a A\left[L k_b B +
        \operatorname{Re}\big((\partial_b Q)P + Q(\partial_b P)\big)\right],
   \qquad L=-\frac{1}{2\alpha^2}-\frac{2}{k^2}.

This evaluates source and target projections and their three gradients instead
of nine dense matrix contractions. Implementation field factors already include
``A``. Monomial gradients use products with an omitted factor, never division
by a wavevector component. Modes on coordinate planes are therefore included.
Volume, assignment correction, conjugate-mode counting and the caller's virial
convention remain as described above.

Prepared field evaluation always calls ``prepare_reciprocal_space(k)`` and
then the returned map's ``apply`` method. The map can be dense, separable, or
custom. Global strain has a separate optional exact-type marker,
``reciprocal_strain_preparation_kernel``, paired with
``prepare_reciprocal_strain(k)``. An inherited marker does not enable a derived
kernel's specialized strain contraction. The local real-space strain hook returns a contracted field; reciprocal and
self strain hooks prepare maps with their own ``apply`` methods. Spatial derivative bundles
apply the base Fourier map once and multiply by the derivative monomials.

CPU B-spline gathers reuse a compact per-particle axis stencil and factor the
same tensor-product interpolation into z, y and x sums. This preserves the
assignment adjoint up to floating-point summation order. Stencils are local to
the gather, so moving particles and changing cells need no cache invalidation.
Custom interpolation policies and device gathers retain the point-visitor path.
