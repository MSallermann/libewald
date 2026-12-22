Complete Ewald evaluation
=============================

``PreparedPlan::evaluate_into`` combines the real-space sum, nonzero
reciprocal-space sum, self correction, and zero mode:

.. math::

   y_i = y_i^{\mathrm{real}} + y_i^{\mathrm{reciprocal}}
       + y_i^{\mathrm{self}} + y_i^{\mathrm{zero}}.

The self term already carries its subtractive sign in the kernel's self
operator. A complete call supplies the current kernel-specific zero-mode
context; sources and the cell can change independently of the prepared kernel.

Pass ``EwaldCutoffs`` and a vector of ``FieldKernel`` objects to prepare direct
Ewald. Pass ``ParticleMeshParameters``, an FFT backend, and an interpolation
policy to prepare PME. The same output and neighbor-list descriptors are used
by both paths. Select an individual contribution with ``EwaldStage`` when
validating or composing a calculation.

Combining reciprocal contributions from different sources
-------------------------------------------------------------

Plans with different source tensor shapes can share an inverse FFT when their
output fields use the same component layout. For example, dipole and quadrupole
sources can both produce a ``SpatialDerivativeBundle`` containing the electric
field and its derivatives. Bind the plans once, then accumulate before gathering:

.. code-block:: cpp

   auto sum = dipole_plan.make_reciprocal_accumulator({std::cref(quadrupole_plan)});
   auto sum_work = sum.make_workspace(executor);

   // Each evaluation: source workspaces are ordinary plan workspaces.
   sum.clear(sum_work, executor);
   dipole_plan.accumulate_reciprocal(
       positions, dipoles, dipole_work, sum_work, executor);
   quadrupole_plan.accumulate_reciprocal(
       positions, quadrupoles, quadrupole_work, sum_work, executor);
   sum.evaluate_into(positions, outputs, sum_work, executor);

The final call executes one inverse FFT batch and gathers the summed fields.
Source spectra remain available through each plan's ``source_spectrum`` for
reciprocal virials. Real-space, self and zero-mode contributions are still added
separately using the existing stage API. Source particle sets may differ; the
final positions specify the common targets.

An optional final ``scale`` argument to ``accumulate_reciprocal`` weights the
output contribution, without scaling the retained source spectrum. This supports
different multipole normalization factors when combining source ranks.

For symmetric multipole kernels and their derivative bundles, sum the scalar
potential first to avoid expanding the output derivatives for every source rank:

.. code-block:: cpp

   auto sum = dipole_plan.make_factored_reciprocal_accumulator(
       {std::cref(quadrupole_plan)}, executor);

The clear, accumulate and evaluate calls are unchanged. This path contracts each
source into one complex potential coefficient per mode and output field, sums
the weighted potentials, then expands the common field/derivative spectra once.
It supports both complex and native real transforms on FFTW and cuFFT. Source
transforms and the final inverse batch are unchanged. Preparation stores a common
expansion and scalar source operators; existing plan workspaces remain usable for
ordinary evaluation.

Custom kernels opt in with an exact-type ``reciprocal_potential_kernel`` alias,
``reciprocal_potential()`` returning a scalar-result kernel, and
``potential_expansion(k)`` returning the complex output factors. Those factors
must depend only on wavevector, output layout and ``potential_expansion_sign()``;
all source-dependent and radial factors belong in the scalar kernel. A shared
output layout and sign must therefore promise identical expansions. Unsupported
kernels remain usable with the ordinary accumulator above.

Binding checks the cell, grid, interpolation and each output's shape and layout.
Stateful interpolation policies must support equality comparison. Kernel
``result_layout`` types identify component ordering; a kernel may instead declare
``reciprocal_output_layout`` as an explicit shared layout tag. Without either
alias, only identical concrete kernel types are accepted. Shared tags promise
compatible component semantics; matching component counts alone is insufficient.
Each source retains its own reciprocal cutoff and operator normalization.

Bindings retain the prepared cell states. After a cell update, construct a new
accumulator and workspace; the updated source plan is rejected by old bindings.
Call ``clear`` before starting each sum. Evaluation consumes the accumulated
spectrum; a second evaluation requires another clear and accumulation. An empty
sum evaluates to zero, and ``WriteMode::add`` adds the result to existing fields.
Calls sharing a workspace must run in order on the same executor/stream.

The accumulator allocates one additional output grid and inverse FFT scratch.
It reuses the first plan's inverse FFT plan and each source workspace's result
grid as temporary storage, preserving the existing optimized reciprocal kernels.
Evaluation performs no scratch allocation. This API reduces inverse transforms;
it does not reduce the storage allocated by existing source workspaces.

Automatic vacuum padding
----------------------------

``pad_slab`` can construct a padded cell from the occupied particle interval
along the slab normal. It adds at least the requested distance on each side,
preserves triclinic in-plane skew, and returns translated copies of the
positions:

.. code-block:: cpp

   auto padded = libewald::pad_slab(cell, positions, 12.0);
   libewald::PreparedPlan plan(padded.cell, cutoffs, kernels, executor);
   plan.evaluate_into(padded.positions.view(), sources, outputs, workspace,
                      neighbors, executor);

The input cell is never shrunk and the input positions are not modified. The
returned cell and positions must be used together. The padding helper only
chooses the 3D periodic geometry; it does not change the boundary condition
of the Ewald calculation.

The plan does not resize caller-owned fields or allocate evaluation scratch.
CUDA work is queued on the supplied executor and requires explicit
``synchronize`` before host access.
