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

``OpenMPExecutor`` and ``CudaExecutor`` use the same numerical stages. CUDA
submits work to the supplied stream; synchronize before reading device results
or destroying buffers. The optional benchmarks use this prepared workflow but
are kept separate from correctness tests because their compile and run times
are substantially higher.
