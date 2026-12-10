CUDA Ewald evaluation
=====================

``EwaldPlan<Kernel, CudaExecutor>`` evaluates the complete direct Ewald sum:
real space, nonzero reciprocal modes, self correction, and the zero mode.
It uses the same numerical tasks and ``evaluate_into`` interface as the CPU.
Caller-owned device buffers are exposed through ``TensorFieldView``, including
signed particle and component strides. ``ParticleMeshPlan`` and
``PreparedPlan`` also support CUDA through ``CufftBackend``.
Each GPU thread accumulates the real-space contribution for one target particle
from an explicit neighbor provider. ``VerletNeighborList<Real, CudaExecutor>``
builds candidate rows on the GPU; caller-owned CSR lists and
``AllPairsNeighborList`` are also supported. Periodic self images are included;
only the central self interaction is excluded. Reciprocal modes use the shared
reduction tasks. ``RealSpacePlan`` and ``ReciprocalSpacePlan`` remain available
when only an individual contribution is needed.

Building
--------

Use CUDA 12 or newer and a supported host compiler. PME uses cuFFT and
floating-point atomic scattering; double-precision scattering requires compute
capability 6.0 or newer. Select the CUDA toolkit
explicitly if the system's default ``nvcc`` is older. For example, with a GPU
of compute capability 7.5:

.. code-block:: console

   cmake -S . -B build/cuda \
     -DLIBEWALD_ENABLE_CUDA=ON \
     -DLIBEWALD_BUILD_EXAMPLES=ON \
     -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc \
     -DCMAKE_CUDA_ARCHITECTURES=75 \
     -DCMAKE_BUILD_TYPE=Release
   cmake --build build/cuda --parallel
   ctest --test-dir build/cuda --output-on-failure
   ./build/cuda/example_cuda_ewald
   ./build/cuda/example_cuda_particle_mesh

Choose ``CMAKE_CUDA_ARCHITECTURES`` for your actual GPU. CUDA tests compile even
without a GPU; CTest reports them as **skipped** if no usable device or driver
is present. CPU tests still run. CUDA is off by default and adds no dependency
to CPU-only builds.

The native C++ CUDA backend and the CUDA factories used by the C and Python
APIs are separate build choices. The latter compile several built-in kernel
instantiations and can substantially increase compile time. Enable them only
when those APIs need CUDA by adding
``-DLIBEWALD_ENABLE_CUDA_C_API=ON``. This option requires
``-DLIBEWALD_ENABLE_CUDA=ON``; with it disabled, native C++ CUDA remains
available while C and Python CUDA evaluation reports ``EW_UNSUPPORTED``.

Consumers enable CUDA in their CMake project and link ``libewald::cuda``.
Compile launch call sites as ``.cu`` files. The target supplies CUDA C++20,
extended lambdas, and ``--expt-relaxed-constexpr`` for the shared ``std::array``
indexing code. NVIDIA documents that flag in the
`NVCC manual <https://docs.nvidia.com/cuda/archive/12.4.0/cuda-compiler-driver-nvcc/index.html#expt-relaxed-constexpr-expt-relaxed-constexpr>`_.

Prepared calculation
--------------------

``examples/cuda_ewald.cu`` is a complete dipole example. The essential steps
are allocation, explicit upload, repeated evaluation, and explicit download:

.. code-block:: cpp

   using Real = float;
   using Kernel = libewald::CartesianMultipoleKernel<
       1, 0, libewald::MultipoleKernelConvention::physical_field, Real>;

   libewald::CudaExecutor executor(0); // Device 0, its default stream.
   libewald::EwaldPlan plan(cell, Kernel(0.7f),
       libewald::EwaldCutoffs<Real>{.real_space = 5.0f, .reciprocal_space = 6.0f}, executor);
   libewald::EwaldWorkspace<Kernel, libewald::CudaExecutor> workspace(
       plan.reciprocal_vectors().size(), executor);
   Kernel::zero_mode_context_type context;
   context.volume = cell.volume(); // Conducting boundary; supply total_dipole for finite exterior permittivity.
   libewald::CudaHostBuffer<Real> positions(3 * count), dipoles(3 * count), field(3 * count);
   // Fill positions.data() and dipoles.data(), or construct TensorFieldViews over them.
   libewald::CudaBuffer<Real> device_positions(3 * count, executor);
   libewald::CudaBuffer<Real> device_sources(3 * count, executor);
   libewald::CudaBuffer<Real> device_field(3 * count, executor);

   device_positions.upload_async({positions.data(), 3 * count}, executor);
   device_sources.upload_async({dipoles.data(), 3 * count}, executor);
   libewald::TensorFieldView<const Real, 3> r(device_positions.data(), count);
   libewald::TensorFieldView<const Real, 3> s(device_sources.data(), count);
   libewald::TensorFieldView<Real, 3> output(device_field.data(), count);

   libewald::VerletNeighborList<Real, libewald::CudaExecutor> neighbors;
   neighbors.rebuild(cell, r, 5.0f, 0.5f, executor);
   libewald::evaluate_into(plan, r, s, output, context, workspace, neighbors.view(), executor);
   device_field.download_async({field.data(), 3 * count}, executor);
   executor.synchronize(); // Now field is readable and the upload sources can be reused.

``evaluate_into`` overwrites the result and enqueues work without allocating,
transferring particle arrays, or synchronizing. Reuse the plan, workspace, and
buffers at each step. Geometry arrays are allocated and uploaded during
construction. ``plan.update_cell(new_cell, executor)`` waits for pending work on
that stream and rebuilds them. Then call
``workspace.prepare(plan.reciprocal_vectors().size(), executor)`` to accommodate
any increase in reciprocal modes. Update positions and boundary context, and
rebuild the neighbor list when the cell changes. Finish outstanding uses on
other streams before replacing storage.

The zero-mode context is explicit host data. ``kernel.self()`` and
``kernel.zero_mode(context)`` run once on the host; their uniform results are
copied into a single device correction task. Particle sources stay on the GPU.
The context may be reused after evaluation returns, while device buffers,
plan, workspace, neighbor rows, and stream must outlive queued work.

``CudaBuffer(count, executor)`` allocates on the explicitly selected device and
value-initializes every element with ``T{}``, matching CPU buffers. Allocation
is a synchronous preparation step; reuse these buffers during evaluation.
The allocation records its device, so cleanup also works when a different
device is current. Transfers reject executors from a different device.

``upload_async`` and ``download_async`` enqueue transfers without waiting.
They require pinned host memory: use ``CudaHostBuffer<T>`` or externally
allocated/registered pinned memory. Pageable spans are rejected rather than
silently introducing blocking transfers. Spans must match the full allocation.
Keep both buffers alive until completion, leave upload sources unchanged, and
read download destinations only after ``executor.synchronize()``. No implicit
migration or host fallback occurs. ``CudaHostBuffer`` is portable across devices
and also value-initializes its elements.

One workflow on CPU and GPU
---------------------------

Include ``libewald/ewald/direct.hpp`` and, for CUDA, ``libewald/backends/cuda.hpp``.
The executor selects the backend without changing the calculation. Plans and
neighbor lists receive it on each operation; neither retains an executor or stream:

.. code-block:: cpp

   libewald::OpenMPExecutor executor; // Or: libewald::CudaExecutor executor(0);
   using Executor = decltype(executor);
   libewald::EwaldPlan plan(cell, kernel, cutoffs, executor);
   libewald::EwaldWorkspace<Kernel, Executor> workspace(plan.reciprocal_vectors().size(), executor);
   const Real cutoff = cutoffs.real_space;
   libewald::VerletNeighborList<Real, Executor> neighbors;
   neighbors.rebuild(cell, positions, cutoff, skin, executor);

   if (neighbors.needs_rebuild(cell, positions, cutoff, executor))
       neighbors.rebuild(cell, positions, cutoff, skin, executor);
   libewald::evaluate_into(plan, positions, sources, output, context, workspace,
                          neighbors.view(), executor);
   executor.synchronize(); // Same call on CPU and CUDA.

Pass field views into evaluation. They address host storage for CPU execution
and device-accessible storage for CUDA execution. Allocation and transfers
remain explicit. CPU evaluation completes before return; CUDA enqueues work.
``executor.synchronize()`` waits for the CUDA executor's stream and reports
asynchronous errors. On CPU it is a no-op, so callers need no backend-specific
branch. Work submitted to the same CUDA stream is ordered; synchronize when
completion is needed, rather than after every evaluation. Synchronization does
not copy device data to the host; use an explicit download for host access.
The numerical target loop and Verlet searches are shared; executor backend
operations implement allocation, dispatch, scans, and reductions.

The built-in Verlet construction is currently an all-pairs O(N²) search.
Candidate counting, CSR filling, and reference-position copying run in parallel;
CUDA uses a device prefix scan. Only the total index count is returned to the
host to size the allocation. Rebuilding may allocate and waits for completion.
``needs_rebuild`` uses preallocated buffers and a device reduction, returning
only a scalar flag to the host. The movement check therefore synchronizes,
but does not download positions. Checks that detect changed host metadata
(cell, cutoff, or particle count) can return immediately. Repeated evaluation and validity checks allocate no scratch storage.
Checks on the same list must not run concurrently because they reuse scratch.

Reciprocal-space contribution
-----------------------------

.. code-block:: cpp

   libewald::ReciprocalSpacePlan reciprocal(cell, kernel, k_cutoff, executor);
   libewald::EwaldWorkspace<Kernel, libewald::CudaExecutor> workspace(
       reciprocal.mode_count(), executor);
   reciprocal.evaluate_into(positions, sources, reciprocal_field, workspace, executor);

Include ``libewald/ewald/direct/reciprocal_space.hpp``. Inputs and outputs are device field
views; execution, transfers, and lifetime rules match the real-space plan.
Workspace capacity counts reciprocal vectors. After ``update_cell(cell, executor)``,
call ``workspace.prepare(reciprocal.mode_count(), executor)``. See
:doc:`reciprocal_space_sum` for the reduction algorithm and normalization.

Real operators, purely imaginary derivative operators, fully complex operators,
and custom kernel contractions are supported. The reciprocal method and its
contraction helpers must be device callable. Built-in Coulomb, Yukawa, multipole,
and strain derivative kernels support this path in float and double precision.

Particle-mesh evaluation
------------------------

Include ``libewald/backends/cufft.hpp`` and ``libewald/ewald/particle_mesh.hpp``.
Prepare the plan and workspace with an explicit executor:

.. code-block:: cpp

   libewald::ParticleMeshPlan plan(
       cell, kernel, parameters, libewald::CufftBackend<Real>{},
       libewald::BSplineMeshInterpolation<4, Real>{}, executor);
   libewald::ParticleMeshWorkspace workspace(plan, executor);
   libewald::evaluate_into(plan, positions, sources, output, context,
                          workspace, neighbors.view(), executor);

The views address device memory. Assignment, reciprocal contractions, inverse
transforms, gather, real space and corrections stay on the GPU. Trilinear and
B-spline interpolation use the same stencil code as CPU evaluation. CUDA scatters
with atomics into one source mesh; it does not allocate a mesh per GPU worker.

For runtime-sized output lists, use ``std::vector<FieldKernel<Real, CudaExecutor>>``
and ``PreparedPlan(cell, parameters, kernels, CufftBackend<Real>{},
DynamicBSplineInterpolation<Real>{4}, executor)``. Pair each device output view
with its host context in ``FieldOutput<Real>`` and call ``plan.evaluate_into``.
Source assignment and one forward FFT are shared, followed by a batched inverse.
Each field can have a different tensor shape and custom contraction.

The workspace owns mesh buffers and FFT scratch, prepared once. cuFFT automatic
work-area allocation is disabled. Executions set the supplied stream and work
area each time, so separate workspaces can overlap on separate streams using
the same plan. See NVIDIA's
`cuFFT stream and work-area contract <https://docs.nvidia.com/cuda/archive/12.3.0/cufft/index.html#streamed-cufft-transforms>`_.
No executor is stored by the libewald plan. Cell updates take the executor,
retain transforms and rebuild geometry and operators. For ``PreparedPlan``,
create a new workspace after the update; stale workspaces are rejected.

``examples/cuda_particle_mesh.cu`` is a complete dipole example. The main PME
API, normalization and interpolation correction are described in
:doc:`particle_mesh_sum`. Atomic scatter ordering can change roundoff between
runs; compare fields with a precision-appropriate tolerance.

External neighbor lists
-----------------------

``NeighborListView(offsets, indices, particle_count)`` borrows CSR arrays in the
executor's memory space. Offsets has ``particle_count + 1`` entries starting
at zero; each row contains valid, duplicate-free source indices. Supply full
directed rows rather than a half list. Include self indices when noncentral
periodic self images fall within the real-space cutoff. The evaluator excludes
only the central self image and performs the exact image/cutoff test itself.
An empty row contributes zero to the real-space result; other Ewald terms still apply.

.. code-block:: cpp

   libewald::NeighborListView neighbors(offsets_ptr, indices_ptr, count);
   libewald::evaluate_into(plan, positions, sources, output, context, workspace,
                          neighbors, executor);
   // Explicit unfiltered reference, through the same evaluation entry point:
   libewald::evaluate_into(plan, positions, sources, output, context, workspace,
                          libewald::AllPairsNeighborList(count), executor);

A custom provider may instead implement ``particle_count()`` and
``neighbors(target)`` as described in :doc:`neighbor_list`. For CUDA the
provider must be trivially copyable and its accessors and range iteration must
be device callable. Do not copy host-owning containers into a device launch.

Execution and lifetime
----------------------

``CudaExecutor(device, stream)`` selects a device explicitly and borrows a stream
belonging to it. Omitting the stream selects that device's default stream.
Every launch, transfer, synchronization, and allocation selects the required
device and restores the caller's previous device; callers need no surrounding
``cudaSetDevice`` calls. A borrowed stream must belong to the supplied device.

All executors satisfy ``ExecutionPolicy``. Their ``for_each(count, callback)``
invokes ``callback(index)``; CUDA callbacks must be device callable. Host algorithms additionally use ``HostExecutionPolicy``, which provides
synchronous ``for_each_worker(count, callback(index, worker))`` and
``concurrency()`` for host per-worker scratch. The shared real-space and
neighbor-list algorithms need only the common execution contract. Direct and reciprocal
evaluation use ``SumExecutionPolicy``, supported by every built-in executor.
Its ``reduce_sum`` operation owns per-worker or per-lane accumulators; numerical
tasks never address scratch by a hardware worker index. Tasks must satisfy
``SumReductionTask``; CUDA also requires them to be trivially copyable and their
methods to be device callable.

The executor caches ``cudaDevAttrMaxGridDimX`` during construction. Both loop
and reduction launches use enough 128-thread blocks to cover their work,
limited by that device's maximum x grid dimension. Loops assign one item per
thread; reductions assign one row per warp (four rows per block). Grid-stride
loops handle work beyond the launch limit. This cap enforces a hardware limit;
it is not an occupancy tuning heuristic. No device-attribute query is made
when launching work.

.. code-block:: cpp

   executor.for_each(count, [pointer] __device__(std::size_t i) {
       pointer[i] *= 2;
   });
   executor.synchronize();

Launch failures throw immediately; ``synchronize()`` reports asynchronous
failures. Keep the stream and referenced storage alive until work completes.
Use the same stream for uploads, evaluation, and downloads, or establish
dependencies with CUDA events yourself. Cell updates and neighbor rebuilds
require outstanding uses on other streams to finish before replacing storage.
Finish queued uses before freeing or moving over a buffer. Results must have
disjoint components and must not alias inputs. Views carry layout, not
memory-space tags: do not pass host pointers to CUDA calculations or dereference
device views on the host.

Preparation (allocation, cell updates, neighbor rebuilds) may synchronize.
A movement check also waits because it returns a host boolean. Repeated
``evaluate_into``, ``upload_async``, and ``download_async`` do not wait or allocate.

Custom kernels and derivatives
------------------------------

The GPU plan uses the existing Ewald kernel and operator-contraction interfaces.
The kernel must be trivially copyable, and its ``real_space`` and ``reciprocal_space`` methods, optional
``contract`` method, and their numerical helpers must be device callable:

.. code-block:: cpp

   [[nodiscard]] LIBEWALD_HOST_DEVICE real_space_operator_type
   real_space(const coordinate_type& r) const noexcept;

Use ``LIBEWALD_HOST_DEVICE`` from ``libewald/core/device.hpp``; it expands to nothing
in ordinary C++. Do not capture host-owned containers or host pointers in kernel
state. C++ concepts check shapes and signatures; CUDA compilation checks whether
the called functions are valid device code.

Coulomb, Yukawa, and multipole kernels support the complete sum in both
``float`` and ``double``. Multipole spatial derivatives and
``StrainDerivativeKernel`` use the same prepared API. The CUDA tests compare
complete fields against CPU evaluation and independently combined contributions,
including a custom two-component Yukawa kernel with a complex packed operator,
nonzero zero modes, strided fields, cell updates, and periodic self images.
``self()`` and ``zero_mode()`` need not be device callable; their returned values
must be trivially copyable and usable by the device contraction/broadcast.

API reference
-------------

.. doxygenclass:: libewald::CudaExecutor
   :members:

.. doxygenclass:: libewald::CudaBuffer
   :members:

.. doxygenclass:: libewald::CudaHostBuffer
   :members:

See :cpp:class:`libewald::EwaldPlan` for the shared prepared interface.

.. doxygenclass:: libewald::CufftBackend
   :members:
