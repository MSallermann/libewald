# Start here: using and reading libewald

libewald computes fields produced by sources in a three-dimensional periodic
cell. A **kernel** describes the interaction; a **prepared plan** combines it
with the cell and numerical method. The same evaluation API supports direct
Ewald and particle-mesh Ewald (PME).

**To use the library, start with
[the complete C++ example](../examples/prepared_plan.cpp), then
[`ewald/evaluation.hpp`](libewald/ewald/evaluation.hpp). To understand the
implementation, follow [one evaluation](#follow-one-evaluation) below.**

## First calculation

The [example](../examples/prepared_plan.cpp) evaluates the Coulomb potential of
two charges with zero net charge. It shows every include, allocation, and call.
With a C++20 compiler and CMake installed, build and run it from the repository
root. This direct-Ewald example does not need FFTW:

```sh
cmake -S . -B build/first -DBUILD_TESTING=OFF \
  -DLIBEWALD_BUILD_EXAMPLES=ON -DLIBEWALD_ENABLE_FFTW=OFF
cmake --build build/first --target example_prepared_plan
./build/first/example_prepared_plan
```

For PME dependencies and linking from your own project, see
[installation](../docs/installation.rst). The CMake target is `libewald::ewald`.
The [first-calculation guide](../docs/getting_started.rst) explains the units,
splitting parameter, cutoffs, and meaning of the result. The returned potential
is a field; the application contracts fields with sources to obtain energies,
forces, and other [observables](../docs/observables.rst).

Read the example in this order:

1. **Describe the system.** `PeriodicCell` stores the lattice vectors as columns.
   `TensorField<double, 3>` holds one Cartesian position per particle;
   `TensorField<double>` holds one scalar charge per particle.
2. **Choose the interaction and execution.** `CoulombPotentialKernel` maps
   charges to potentials. `OpenMPExecutor` supplies CPU execution.
   `FieldKernel` wraps each concrete kernel for an ordered list of output fields.
3. **Prepare reusable work.** `PreparedPlan` fixes the cell, cutoffs, and kernel
   list. `make_workspace()` allocates mutable scratch for one evaluation at a time.
4. **Bind inputs and outputs.** Views borrow particle storage. `FieldOutput`
   pairs an output view with any required boundary context. Outputs follow the
   same order as the kernel list. `AllPairsNeighborList` supplies real-space
   candidates in this small example.
5. **Evaluate.** `evaluate_into()` writes the fields at the supplied particle
   positions. Reuse the plan, workspace, descriptors, and outputs as positions
   and sources change. Overwrite is the default; `WriteMode::add` accumulates.

Switching to PME changes plan construction: supply `ParticleMeshParameters`,
an FFT backend such as `FftwBackend`, and an interpolation policy such as
`DynamicBSplineInterpolation`. Allocate a workspace for the new plan; the
evaluation call has the same form. See the [C++ workflow](../docs/workflow.rst)
for the constructor and the rules for updating cells and neighbor lists.

## Which headers do I open?

These are reading paths, rather than a list of everything installed. Paths
below are relative to `include/libewald/`.

Namespaces name the subsystem responsible for a declaration:

| Namespace | Responsibility | First header |
| --- | --- | --- |
| `libewald` | Application workflow, tensors, periodic geometry | `ewald/evaluation.hpp`, `core.hpp` |
| `libewald::evaluation` | Prepared state, kernel dispatch, workspaces, reciprocal accumulation | `ewald/evaluation/plan.hpp` → `ewald/evaluation/dispatch.hpp` |
| `libewald::mesh` | Grids, interpolation, FFT interfaces, assignment and mode tasks | `ewald/mesh/interpolation.hpp` |
| `libewald::execution` | Executors, memory adapters, collective algorithms | `execution/concepts.hpp` → `execution/host.hpp` |
| `libewald::kernels` | Analytical interactions and SIMD implementations | `kernels/coulomb_potential.hpp` |
| `libewald::backends` | FFTW, cuFFT and hipFFT adapters | `backends/fftw.hpp` |
| `libewald::summation` | Low-level real, reciprocal, self and zero-mode tasks | `ewald/summation/` |
| `libewald::c_api::bridge` | Conversion and dispatch across the compiled C interface | `c/bridge/` |

For example, `execution::OpenMPExecutor`, `kernels::CoulombPotentialKernel`,
`mesh::BSplineMeshInterpolation`, and `backends::FftwBackend` name their owners.
Their established names in `libewald` remain available through using-declarations:
`libewald::OpenMPExecutor` is the same type as `libewald::execution::OpenMPExecutor`.
Existing public include paths and template argument deduction remain supported.
Rebuild C++ libraries and applications together after this namespace migration;
source aliases do not preserve old C++ mangled symbols. The C ABI is unchanged.

| What you want to understand | Open these in order |
| --- | --- |
| Call the C++ evaluator | [`ewald/evaluation.hpp`](libewald/ewald/evaluation.hpp) → [`ewald/evaluation/config.hpp`](libewald/ewald/evaluation/config.hpp) → [`ewald/evaluation/field.hpp`](libewald/ewald/evaluation/field.hpp) → [`ewald/evaluation/plan.hpp`](libewald/ewald/evaluation/plan.hpp) |
| Store positions, sources, and results | [`core/tensor.hpp`](libewald/core/tensor.hpp) → [`core/tensor_field.hpp`](libewald/core/tensor_field.hpp) → [`core/tensor_operations.hpp`](libewald/core/tensor_operations.hpp) |
| Describe periodic geometry and pair candidates | [`core/periodic_cell.hpp`](libewald/core/periodic_cell.hpp) → [`core/lattice_vectors.hpp`](libewald/core/lattice_vectors.hpp) → [`core/neighbor_list.hpp`](libewald/core/neighbor_list.hpp) |
| Understand or write an interaction | [`kernels/coulomb_potential.hpp`](libewald/kernels/coulomb_potential.hpp) → [`core/kernel.hpp`](libewald/core/kernel.hpp) → [custom-kernel example](../examples/coupled_yukawa.cpp) |
| Understand how tasks run | [`execution/concepts.hpp`](libewald/execution/concepts.hpp) → [`execution/host.hpp`](libewald/execution/host.hpp); memory and collective operations are in [`execution/memory.hpp`](libewald/execution/memory.hpp) and [`execution/algorithms.hpp`](libewald/execution/algorithms.hpp) |
| Understand PME's numerical interfaces | [`ewald/mesh/grid.hpp`](libewald/ewald/mesh/grid.hpp) → [`ewald/mesh/interpolation.hpp`](libewald/ewald/mesh/interpolation.hpp) → [`ewald/mesh/fft.hpp`](libewald/ewald/mesh/fft.hpp) → [`backends/fftw.hpp`](libewald/backends/fftw.hpp) |
| Follow the actual evaluation loops | [`PreparedPlan::evaluate_into`](libewald/ewald/evaluation/plan.hpp) → [implementation walkthrough](libewald/README.md) |
| Use the C interface | [`c/api.h`](libewald/c/api.h) → [complete C example](../examples/prepared_plan.c); [`c/kernel_abi.h`](libewald/c/kernel_abi.h) describes compiled kernel extensions |

For include selection, [`ewald.hpp`](libewald/ewald.hpp) collects prepared
evaluation and built-in kernels; [`core.hpp`](libewald/core.hpp) collects tensor,
geometry, and host-execution building blocks. The focused
[`ewald/evaluation.hpp`](libewald/ewald/evaluation.hpp) plus your chosen kernel
and backend headers is enough to start an application. CUDA and HIP entry
headers are explicit: [`execution/cuda.hpp`](libewald/execution/cuda.hpp) with
[`backends/cufft.hpp`](libewald/backends/cufft.hpp), or
[`execution/hip.hpp`](libewald/execution/hip.hpp) with
[`backends/hipfft.hpp`](libewald/backends/hipfft.hpp). See the
[CUDA](../docs/cuda.rst) and [HIP](../docs/hip.rst) guides for device storage.

## Follow one evaluation

For a complete calculation, each requested field is assembled as

```text
field[i] = real_space[i] + reciprocal_space[i] + self[i] + zero_mode[i]
```

The kernel defines the individual contributions, including their signs and
tensor shapes. `EwaldStage` lets you select one contribution. Direct Ewald and
PME differ in how they evaluate the reciprocal contribution:

```mermaid
flowchart TD
    input["Positions and sources"] --> direct["Direct: structure factors → operators → Fourier sum"]
    input --> pme["PME: assignment → FFT → operators → inverse FFT → interpolation"]
    direct --> reciprocal["Reciprocal field"]
    pme --> reciprocal
    reciprocal --> real["Add real-space pairs"]
    real --> self["Add self correction"]
    self --> zero["Add zero mode"]
    zero --> outputs["Output fields"]
```

Start at `PreparedPlan::evaluate_into()` in
[`ewald/evaluation/plan.hpp`](libewald/ewald/evaluation/plan.hpp). Its branches
are the sequence above: validate the call, compute reciprocal work, then add
the other contributions. From there, enter `KernelModel` in
[`ewald/evaluation/dispatch.hpp`](libewald/ewald/evaluation/dispatch.hpp).
That adapter recovers the concrete kernel and tensor types and submits the
numerical tasks. The [implementation walkthrough](libewald/README.md)
names those tasks and their files, including the mesh-differentiation path.

One plan can request several fields from the same sources. Direct Ewald shares
the source structure factors; PME shares assignment and the forward FFT, and
batches the output inverse transforms. A `ReciprocalAccumulator` combines
compatible contributions from different source plans before an inverse FFT;
read it after the ordinary single-plan path.

## What owns what?

| Object | Responsibility and lifetime |
| --- | --- |
| `Tensor` / `TensorField` | Own values: one fixed-shape tensor / a runtime number of such tensors. |
| `TensorView` / `TensorFieldView` / `FieldView` | Borrow values. Typed views have compile-time tensor shapes; `FieldView` carries runtime shape/stride metadata for the prepared API. Strides count scalar elements. |
| `FieldKernel` | Owns a concrete analytical kernel through a shared implementation. Kernels in one plan must accept the same source shape; result shapes can differ. |
| `PreparedPlan` | Retains cell-dependent preparation and, for PME, FFT plans. It does not own particle inputs or outputs or retain the executor/stream. |
| `Workspace` | Owns mutable scratch associated with a preparation state. Use one per concurrent evaluation. After a cell update, refresh it through the supported update overload or make a new workspace. |
| `FieldOutput` / `ContextView` | Borrow output values and any kernel-specific host boundary context. Contexts are read during submission; queued numerical work still needs its input/output storage. |
| `Executor` | Schedules work. Host calls complete before returning; device work requires explicit ordering and synchronization before storage is reused or destroyed. |

Namespace membership describes responsibility, not API stability. Documented
application and extension interfaces are supported; preparation state, dispatch
adapters, and numerical tasks remain implementation machinery. `detail` is
reserved for incidental traits and helpers within headers. Internal headers have
moved into their owning subsystem directories; old `detail/` include paths are
not retained as compatibility interfaces.
`ewald/summation/` contains the low-level contribution algorithms used by the
prepared evaluator and validation code. `core/kernel.hpp`, the execution
concepts, and the FFT interfaces define the contracts for extensions.

## Next steps

- [Kernels and their capabilities](../docs/kernels.rst),
  [multipole representations](../docs/multipoles.rst), and
  [spatial derivative bundles](libewald/ewald/spatial_derivatives.hpp).
- [Strain and reciprocal virials](../docs/strain.rst).
- [Neighbor-list reuse](../docs/neighbor_list.rst),
  [convergence](../docs/field_convergence.rst), and
  [performance](../docs/performance.rst).
- [Python interface](../docs/python.rst) and [C interface](../docs/c_api.rst).
