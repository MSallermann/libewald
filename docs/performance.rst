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
