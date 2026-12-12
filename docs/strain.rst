Cell-deformation derivatives
============================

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
--------------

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
---------------------------------------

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
       libewald::SymmetricMultipoleKernel<1>, 1>;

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
------

.. code-block:: python

   executor = libewald.Executor(threads=4)
   kernel = libewald.MultipoleKernel(0.8, 1)
   derivative = libewald.MultipoleKernel(0.8, 1, strain=True)
   plan = libewald.PreparedPlan(
       cell, [kernel, derivative], real_cutoff, reciprocal_cutoff, executor,
       grid=(32, 32, 32))
   workspace = plan.make_workspace(executor)
   field = np.empty((n, 3))
   response = np.empty((n, 3, 3, 3))
   plan.evaluate_into(positions, dipoles, [field, response], workspace, executor,
                      contexts=[context, context])

Omit ``grid`` for direct Ewald. Both paths share the source Fourier work across
the list. Strain axes follow all ordinary result axes.

From field response to energy response
--------------------------------------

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
----------------------

The mixed charge--dipole examples ``examples/dipole_observables.cpp`` and
``examples/dipole_observables.py`` compute the virial by contracting three
strain fields. They use a neutral triclinic system, fixed Cartesian dipoles,
and both conducting and vacuum spherical boundaries. With the potential
:math:`\phi^q` from ``CoulombPotentialKernel`` and electric fields
:math:`E^q,E^\mu` from the default Cartesian ``MultipoleKernel`` representation, the energy is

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
