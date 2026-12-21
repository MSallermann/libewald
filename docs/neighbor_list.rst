Real-space neighbor lists
=========================

Prepared real-space evaluation accepts an image-aware object satisfying the
``RealSpaceNeighborList`` concept. Each row reports candidate source/image
pairs:

.. code-block:: cpp

   libewald::ExternalNeighborList neighbors(
       row_offsets, row_offsets_stride,
       source_indices, source_stride,
       translation_indices, translation_stride,
       particle_count, translations, translation_count);

``row_offsets`` is a row-pointer array with ``particle_count + 1`` entries:
the entries for target ``i`` occupy the half-open range
``[row_offsets[i], row_offsets[i + 1])``. ``source_indices[e]`` selects the
source particle for entry ``e`` and ``translation_indices[e]`` selects one row
of ``translations``. The three index strides are signed ``std::ptrdiff_t``
values measured in ``std::size_t`` elements. This lets callers provide
interleaved or reversed index buffers without copying them.
The translation table is a packed array of ``Tensor<Real, 3>`` values. The
``ExternalNeighborList`` object borrows every buffer; the caller owns the
storage and keeps it alive and accessible to the selected executor.

For example, one zero-translation interaction per target can be described as:

.. code-block:: cpp

   std::size_t row_offsets[]         = {0, 1, 2};
   std::size_t source_indices[]      = {1, 0};
   std::size_t translation_indices[] = {0, 0};
   libewald::Tensor<double, 3> translations[] = {{0.0, 0.0, 0.0}};

   libewald::ExternalNeighborList neighbors(
       row_offsets, 1, source_indices, 1, translation_indices, 1,
       2, translations, 1);

Each image entry contains a source index and a translation-table index. The
translation table is normally generated for ``cutoff + skin``. The evaluator
still applies the exact cutoff to the stored candidates, but it does not scan
the complete translation table for every source pair.

Use ``AllPairsNeighborList`` for an unfiltered direct calculation. For repeated
evaluations, the built-in ``VerletNeighborList`` can be prepared once and
passed to ``PreparedPlan::evaluate_into``:

.. code-block:: cpp

   libewald::VerletNeighborList<> neighbors;
   libewald::OpenMPExecutor executor;
   neighbors.rebuild(plan.cell(), positions, cutoffs.real_space, 0.5, executor);

   if (neighbors.needs_rebuild(plan.cell(), positions, cutoffs.real_space, executor)) {
       neighbors.rebuild(plan.cell(), positions, cutoffs.real_space, 0.5, executor);
   }

   libewald::FieldOutput<double> output{results.view(), zero_mode_context};
   plan.evaluate_into(positions.view(), sources.view(),
                      std::span<const libewald::FieldOutput<double>>(&output, 1),
                      workspace, libewald::EvaluationNeighbors{neighbors.view()}, executor);

The Verlet list is built with ``cutoff + skin``. It remains valid while every
particle moves less than half the skin from its reference position. A changed
cell or cutoff also requires rebuilding it. Rebuilding is explicit and does
not allocate during evaluation.

Built-in Verlet views retain the reference positions alongside the image rows.
Image indices stay attached to the build geometry when particles wrap or pair
displacements cross a centered-cell boundary. Keep this metadata when passing a
view through an adapter. External rows without reference positions describe
translations relative to the current centered pair displacement.

CPU and CUDA storage
--------------------

``VerletNeighborList<Real, Executor>`` uses the selected executor backend for
storage, row construction, and validity checks. The default executor type is
``OpenMPExecutor``. ``view()`` returns an ``ExternalNeighborList`` over the
owned compact image-aware row storage. CPU direct and PME evaluators accept
the same interface as externally supplied lists.
With CUDA, use
``VerletNeighborList<Real, CudaExecutor>`` and pass device position views to the
same ``rebuild`` and ``needs_rebuild`` methods. See :doc:`cuda` for the common
prepared real-space call site and explicit upload workflow.

Both operations receive their executor explicitly; the list stores no executor
or CUDA stream. When using different streams, order position updates before
validity checks and finish outstanding uses of the list before rebuilding it.

Neighbor rows must be full directed lists. Include self indices when periodic
self images contribute; the evaluator excludes only the central self image.
Rebuilds invalidate borrowed views. Validity checks reuse scratch and are not
safe to run concurrently on one owner; CUDA movement checks synchronize to return a
host boolean; metadata-only checks may return immediately. The centered fractional displacement check can conservatively
request a rebuild in skewed cells.
