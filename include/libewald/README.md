# Following the implementation

Start with the [public API and source-tree guide](../README.md). This page
follows `PreparedPlan` into its implementation. The implementation lives in named subsystem namespaces alongside the public
interfaces. Headers are installed because public templates need their definitions;
installation alone does not make an implementation type a supported application API.

## Read the orchestration first

Open [`PreparedPlan::evaluate_into()`](ewald/evaluation/plan.hpp). It checks
field shapes, contexts, neighbors, workspace identity, and executor compatibility
before writing results. For a complete calculation it computes the reciprocal
field first, then adds real-space, self, and zero-mode contributions. The
`stage` and `write` arguments select a contribution and overwrite/add behavior.

The plan calls methods on `evaluation::KernelInterface`. Follow them to `evaluation::KernelModel` in
[`evaluation/dispatch.hpp`](ewald/evaluation/dispatch.hpp). `FieldKernel` has hidden
the concrete kernel type so a plan can hold a runtime list of different output
kernels. `evaluation::KernelModel<Kernel, ...>` restores that type at each stage boundary.
Inside the numerical tasks, the kernel and tensor shapes are compile-time
types; the inner pair and mesh loops do not dispatch through this virtual
interface for every element.

## Preparation and mutable storage

Before following a numerical loop, locate the objects it reads and writes:

| Code | What it prepares or owns |
| --- | --- |
| [`evaluation/state.hpp`](ewald/evaluation/state.hpp): `PreparedState` | Geometry and prepared kernel operators for one cell and numerical configuration. A cell update builds a replacement state. |
| [`evaluation/dispatch.hpp`](ewald/evaluation/dispatch.hpp): `Geometry`, `KernelModel::prepare` | Lattice translations, reciprocal vectors or mesh modes, interpolation corrections, and concrete prepared operators. The executor's memory adapter places numerical data where tasks run. |
| [`evaluation/mesh.hpp`](ewald/evaluation/mesh.hpp): `Mesh` | FFT backend and forward/backward plans, shared with workspaces. |
| [`evaluation/fft_workspace.hpp`](ewald/evaluation/fft_workspace.hpp): `FftWorkspace` | Independent source/result FFT buffers and backend scratch. The source spectrum is retained separately from the result buffer overwritten by the inverse transform. |
| [`PreparedPlan::Workspace`](ewald/evaluation/plan.hpp), `KernelModel::make_scratch` | Mutable per-evaluation FFT storage and direct-summation scratch. Workspaces retain their prepared state; stale workspace/state combinations are rejected. |

## Trace the reciprocal calculation

For **direct Ewald**, follow these methods in `evaluation::KernelModel`:

1. `structure()` submits `StructureFactorReduction`. For source component `s`,
   particle `j`, and reciprocal vector `k`, it computes
   `rho_s(k) = sum_j source_s(j) * exp(-i k . position(j))`.
   All output fields in the plan share these structure factors.
2. `direct()` applies each kernel's reciprocal operator to `rho(k)` and submits
   `ReciprocalProjection` to sum the resulting modes at particle positions.
   The projection includes the inverse cell volume.
3. Read [`ewald/summation/reciprocal_space.hpp`](ewald/summation/reciprocal_space.hpp)
   for these reduction tasks. Their `accumulate(row, term, value)` methods
   describe one term of a sum; the executor schedules independent rows and
   stores each completed sum.

For **PME**, `evaluate_into()` instead performs this sequence:

| Step | Where to follow it |
| --- | --- |
| `scatter()` transfers particles to the source mesh | `KernelModel::scatter` → `submit_mesh_scatter` / `ScatterParticles` in [`mesh/tasks.hpp`](ewald/mesh/tasks.hpp). [`ewald/mesh/interpolation.hpp`](ewald/mesh/interpolation.hpp) supplies assignment stencils and weights. |
| Forward FFT | `Mesh::forward.execute` → the selected [`FFT backend`](backends/fftw.hpp). The public buffer/plan contract is in [`ewald/mesh/fft.hpp`](ewald/mesh/fft.hpp). |
| `modes()` maps source Fourier channels to result channels | `KernelModel::modes` → prepared batch operators or `ApplyMeshModes` in [`mesh/tasks.hpp`](ewald/mesh/tasks.hpp). Preparation in [`mesh/prepare.hpp`](ewald/mesh/prepare.hpp) supplies mode selection and interpolation-window corrections; evaluation also applies volume normalization. |
| Inverse FFT | `Mesh::backward.execute`, with result channels for all requested fields in one batch. |
| `gather()` interpolates result meshes to particles | `KernelModel::gather` → host `submit_mesh_gather` in [`ewald/mesh/interpolation.hpp`](ewald/mesh/interpolation.hpp), or `submit_device_gather` in [`mesh/tasks.hpp`](ewald/mesh/tasks.hpp). |

With `MeshDifferentiation::spectral`, differential factors are applied to
Fourier channels. With `mesh_weights`, `evaluation::KernelModel` routes those three stage
methods through `DifferentialMeshStorage` in
[`mesh/differentiated.hpp`](ewald/mesh/differentiated.hpp). Follow
[`ewald/mesh/differential.hpp`](ewald/mesh/differential.hpp) for differentiated
stencils and [`kernels/mesh_decomposition.hpp`](kernels/mesh_decomposition.hpp)
for the kernel's source/result differential maps. This moves differentiation
into assignment and gathering and changes the intermediate channel counts.

## Trace the other contributions

`KernelModel::local()` selects the real-space, self, or zero-mode task:

- **Real space:** [`ewald/summation/real_space.hpp`](ewald/summation/real_space.hpp)
  enumerates candidate pairs and periodic images, applies the cutoff, and sums
  `kernel.evaluate_real_space(displacement, source)` into each target.
  [`core/neighbor_list.hpp`](core/neighbor_list.hpp) supplies candidate/image
  mappings; [`core/real_space_tile.hpp`](core/real_space_tile.hpp) describes
  batches of independent pair evaluations for optimized kernels.
- **Self:** [`ewald/summation/self_correction.hpp`](ewald/summation/self_correction.hpp)
  applies the kernel's prepared self operator to each particle's source.
- **Zero mode:** [`ewald/summation/zero_mode.hpp`](ewald/summation/zero_mode.hpp)
  uses the kernel's boundary context and zero-mode rule.

To understand the physical formulas, read
[`kernels/coulomb_potential.hpp`](kernels/coulomb_potential.hpp) alongside
those tasks. The kernel supplies the interaction; the summation code supplies
pair enumeration, phases, reductions, and output writes.

## Execution and optimized paths

[`execution/concepts.hpp`](execution/concepts.hpp) describes the task/executor
contracts. [`execution/host.hpp`](execution/host.hpp) implements serial and
OpenMP scheduling. [`execution/memory.hpp`](execution/memory.hpp) adapts
allocation and transfers; [`execution/algorithms.hpp`](execution/algorithms.hpp)
handles collective operations such as scatter and scans. GPU implementations
share the machinery in [`execution/gpu/`](execution/gpu/) behind the CUDA and HIP public headers.

For CPU SIMD, follow the call from the ordinary stage before opening the
specialization. [`kernels/simd/`](kernels/simd) contains kernel arithmetic,
[`ewald/mesh/simd/interpolation.hpp`](ewald/mesh/simd/interpolation.hpp) contains
vectorized assignment and gathering, and [`kernels/simd/`](kernels/simd/) contains shared SIMD
utilities. These implement the same numerical stages described above.

## Specialized paths to read later

| Use case | Starting point |
| --- | --- |
| Sum reciprocal contributions from different source plans before one inverse FFT | `PreparedPlan::make_reciprocal_accumulator` / `accumulate_reciprocal` in [`plan.hpp`](ewald/evaluation/plan.hpp), then [`evaluation/accumulator.hpp`](ewald/evaluation/accumulator.hpp). That header explains ordinary and scalar-potential sums and the clear/add/evaluate lifecycle. |
| Compute a global reciprocal strain contraction without gathering particle fields | [`ewald/reciprocal_strain.hpp`](ewald/reciprocal_strain.hpp) and [`ewald/reciprocal_strain_traits.hpp`](ewald/reciprocal_strain_traits.hpp). |
| Cross the compiled C kernel boundary | [`c/kernel_abi.h`](c/kernel_abi.h), [`c/export.hpp`](c/export.hpp), then [`c_bridge/import.hpp`](c/bridge/import.hpp). |

Useful executable references are the [prepared-plan example](../../examples/prepared_plan.cpp),
the [accumulator tests](../../tests/cpp/test_reciprocal_accumulator.cpp), and
the [mesh-differentiation tests](../../tests/cpp/test_mesh_differential.cpp).
