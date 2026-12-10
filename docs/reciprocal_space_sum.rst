Reciprocal-space summation
============================

Prepared CPU and CUDA evaluation
--------------------------------

Use the same plan, views, and explicit executor for either backend:

.. code-block:: cpp

   #include <libewald/ewald/direct/reciprocal_space.hpp>

   libewald::OpenMPExecutor executor{4}; // Or CudaExecutor executor(0).
   using Executor = decltype(executor);
   using Kernel = libewald::CartesianMultipoleKernel<1, 0>;
   libewald::ReciprocalSpacePlan plan(cell, Kernel(0.7), 8.0, executor);
   libewald::EwaldWorkspace<Kernel, Executor> workspace(plan.mode_count(), executor);

   plan.evaluate_into(positions, sources, field, workspace, executor);
   executor.synchronize();

Pass field views in the executor's accessible memory. Evaluation overwrites the
output with the nonzero reciprocal contribution and allocates nothing. CUDA
queues both reduction stages on the supplied stream. See :doc:`cuda` for explicit
allocation and pinned transfers. Self correction and the zero mode remain separate.

The first reduction computes the complex structure factor of each wavevector
and applies the kernel operator. The second sums these mode values for each
target. ``SumExecutionPolicy`` defines this operation through
``reduce_sum(rows, terms, task)``. A task adds terms into a zero-initialized
fixed-size scalar array and stores its result once. ``SumReductionTask`` checks
that the accumulator exposes float/double storage and a positive compile-time
size, and that const ``accumulate`` and ``store`` methods return ``void``.
Zero initialization being the additive identity is a semantic requirement.
Scratch ownership and
reduction order belong to the executor: local CPU accumulators or cooperating
GPU lanes, with no global array indexed by worker ID. Floating-point summation
order differs between backends, so agreement is numerical, not bitwise.

Workspaces count reciprocal modes and are independent of particle count and
worker count. After changing the cell:

.. code-block:: cpp

   plan.update_cell(new_cell, executor);
   workspace.prepare(plan.mode_count(), executor);

Both steps are preparation and may allocate or synchronize. Each concurrent
evaluation needs its own workspace and disjoint output storage. Finish earlier
uses on other streams before updating or destroying these objects.

The complete CPU/GPU ``EwaldPlan`` uses these same numerical reductions. The CPU
``PreparedPlan`` shares structure factors across a runtime-sized field list.
Use ``EwaldStage::reciprocal_space`` to request just this contribution and
``plan.make_workspace(executor)`` to prepare scratch; see :doc:`workflow`.
Each field projects its modes independently.

Mathematical definition
-----------------------

Positions are Cartesian coordinates, and each position has one source tensor
of the type declared by the kernel. The cutoff is the maximum reciprocal-vector
norm. The plan includes the ``1 / cell.volume()`` normalization and both signs
of every nonzero reciprocal lattice vector inside that sphere.

The structure factor is

.. math::

   S(\mathbf k) = \sum_j s_j e^{-i\mathbf k\cdot\mathbf r_j}.

Its real and imaginary parts are stored in separate real tensors, retaining the
phase information without ``std::complex`` storage.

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

Pass strided ``TensorFieldView`` objects, or obtain views from owning fields with
``view()``. Evaluation writes into the supplied output view. The zero mode and
self correction are separate terms and are not included. A finite zero mode
still belongs in the complete Ewald sum and is evaluated through
``libewald::zero_mode_into``.
