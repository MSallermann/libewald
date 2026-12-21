Prepared and parallel evaluation
================================

Prepare the plan and workspace outside the timestep loop. The runtime-sized
field list shares work between requested outputs: direct Ewald shares source
structure factors, while PME shares source assignment and the forward FFT.

Evaluation writes into caller-owned fields and does not resize them or allocate
evaluation scratch. Each concurrent evaluation needs its own workspace and
output storage. Finish outstanding work before ``update_cell`` and rebuild the
neighbor list afterwards. Use ``plan.update_cell(cell, workspace, executor)``
to refresh cell-dependent operators while retaining FFT plans and FFT buffers.
Other workspaces and borrowed spectra become stale. The two-argument overload
updates only the plan and requires a fresh workspace.

Reciprocal field and strain operators are prepared using the selected executor:
OpenMP distributes independent modes across CPU workers, while CUDA constructs
the operators in device buffers. Mode selection and interpolation-window
corrections also use the executor. Plans cache the cell-independent window for
their fixed grid/interpolation policy across ``update_cell`` calls. Active masks
and wavevectors are recomputed for the new cell; cutoff crossings are not frozen.
``PreparedReciprocalStrain.update_cell(cell, executor)`` retains its window too;
recreate its workspace after the update.

Preparation still compacts active mode metadata deterministically on the host.
CUDA currently downloads the selected corrections/wavevectors for this step and
uploads wavevectors for operator construction; the numerical window, selection,
and operator calculations run on the device. Preparation synchronizes before
releasing temporary storage; steady-state evaluation remains asynchronous on
CUDA. Custom CUDA kernels must provide device-callable reciprocal preparation
methods, and interpolation policies must have device-callable ``fourier_window``
methods. Host custom interpolation policies must support concurrent read-only
window evaluation, including inactive grid frequencies (noninvertible windows
are rejected only when active).

``OpenMPExecutor`` and ``CudaExecutor`` use the same numerical stages. CUDA
submits work to the supplied stream; synchronize before reading device results
or destroying buffers. The optional benchmarks use this prepared workflow but
are kept separate from correctness tests because their compile and run times
are substantially higher.

For host spectral PME with enough source components to occupy the OpenMP
workers, assignment partitions the component grids between workers. Each grid
receives particles in their original order, avoiding atomic updates and extra
per-thread meshes. Scalar sources and source tensors smaller than the worker
count retain particle-parallel assignment. This scheduling applies to ordinary
and Highway kernels alike; it does not change interpolation weights or precision.
Native real FFT storage also uses direct row addressing during assignment and
gather, avoiding repeated division to locate padded rows.

For host PME with ``MeshDifferentiation::mesh_weights``, selecting
``SimdBSplineMeshInterpolation`` or ``SimdDynamicBSplineInterpolation`` enables
Highway assignment and gathering of differentiated weights. Gathering contracts
the x/y weights while keeping z stencil lanes in SIMD vectors, reuses mesh reads
across derivatives,
and applies the prepared sparse result map once per particle. This supports
real and complex FFT storage, mixed core channels, higher derivatives and
strided output fields. Both ``MeshSimdAxis`` settings use stencil lanes for
this differentiated contraction. Assignment partitions complete x planes among
host workers, so each mesh value has one writer. Each worker scans the particles
and updates its owned rows with SIMD along z, avoiding atomic additions and
particle-sized scratch buffers. The source map and its derivative signs are
contracted once per intersecting particle and slab. Wrapped rows and SIMD tails
preserve repeated periodic indices. Scanning particles per slab trades repeated
stencil construction for independent writes; scaling depends on grid shape,
worker count and the spatial distribution of particles.

Core mode evaluation and FFTs retain their existing implementations. Select the
SIMD interpolation policy to enable these mesh paths; the SIMD interaction
kernel alone does not select them.

Complete PME also includes real-space neighbor traversal. With
``AllPairsNeighborList``, every evaluation scans all source pairs and candidate
periodic images, regardless of how few survive the cutoff. The traversal reuses
periodic wrapping across each source's images and preserves their accumulation
order, but the pair search remains quadratic in the particle count.

For repeated evaluations, prepare a ``VerletNeighborList`` and pass its ``view()``
to the plan. Check ``needs_rebuild`` after moving particles and rebuild when
needed; see :doc:`neighbor_list` for the complete call sequence. The exact
real-space cutoff is still applied during evaluation. Include construction and
rebuild frequency when measuring application performance: the current builder
also searches all pairs, so rebuilding on every step can erase the reuse benefit.
The optional ``benchmark_complete_pme_simd`` reports construction, validity
checks, real-space, reciprocal-space and complete evaluation separately.
