# CPU/GPU comparison

`benchmark_backends` compares prepared direct Ewald and PME evaluations of
1024 unit dipoles in double precision. It runs OpenMP with 1, 2, 3 and 4
threads, then CUDA device 0, on the same positions and sources. FFTW uses the
same thread count as the OpenMP executor. The executable verifies the actual
OpenMP team size before timing.

```sh
cmake -S . -B build/cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DLIBEWALD_ENABLE_CUDA=ON \
  -DLIBEWALD_ENABLE_OPENMP=ON \
  -DLIBEWALD_ENABLE_FFTW=ON \
  -DLIBEWALD_BUILD_BENCHMARKS=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/cuda --target benchmark_backends --parallel
OMP_PROC_BIND=false build/cuda/benchmark_backends
```

Select the toolkit, supported host compiler, and architecture for your machine.
The defaults are nine timed evaluations after two warmups. `--help` lists the
options for repeat counts and CSV destination. Run from the repository root;
the default output is `benchmark/results/backends.csv`.

Generate a PNG from the saved CSV without rerunning the benchmark:

```sh
python benchmark/plot_backends.py benchmark/results/backends.csv
```

This writes `benchmark/results/backends.png`. Bars show medians and orange
diamonds show minima; the two methods use separate linear time axes.
Install plotting dependencies with `python -m pip install -e '.[benchmark]'`.

The cubic cell has side approximately 19.049, retaining the earlier benchmark's
density of 32 particles per volume 6³. Positions have a minimum periodic
separation of 0.4; randomly oriented dipoles have unit magnitude. Both methods
use alpha 0.7, real cutoff 5, reciprocal cutoff 5, conducting boundary conditions,
and a Verlet list with skin 0.5. PME uses a 64³ grid and B-spline order 6.
These are fixed comparison settings, not parameters optimized for each backend.

Timing measures a complete field evaluation and waits for executor completion.
Plans, buffers, FFT scratch, neighbor lists, and CPU/GPU transfers are outside
the timed region. The same list is reused for every evaluation of a static
configuration. The benchmark therefore measures steady-state evaluation, not
the total cost of a simulation step. CUDA uses the same double precision as CPU.

Console output gives median/minimum times and relative field error. CSV also
records parameters, GPU model, maximum component error, and speedup relative
to the **one-thread OpenMP case of the same method**. The error is
`||field - direct_omp1||₂ / ||direct_omp1||₂` over all particle components.
The reference uses the same cutoffs, so this measures PME approximation and
backend arithmetic differences, not the truncation error of the Ewald sum.
CUDA thread columns contain zero: GPU launch sizes are selected by the executor.

## GPU PME stage timings

Use the same system and numerical settings to profile only CUDA PME:

```sh
build/cuda/benchmark_backends --gpu-stages --warmups 20 --repeats 101
python benchmark/plot_backends.py benchmark/results/gpu_stages.csv
```

This produces `gpu_stages.csv` and `gpu_stages.png` under `benchmark/results`.
The stages are mesh clearing, particle spreading, forward FFT, reciprocal
operators, inverse FFT, gathering, real space, and self/zero-mode corrections.
CUDA events are recorded on the executor stream, with one synchronization at
the end of each evaluation. There is no host synchronization between stages.
The timings measure stream elapsed time, which can include gaps in host launch
submission; event recording itself also adds some overhead.

The CSV includes means, medians, minima and each stage's fraction of the mean
GPU total. The plot uses means so the stage shares add to 100%. A separate
uninstrumented `evaluate_into` wall time provides a check on profiling overhead;
the profiled field must also agree with that normal evaluation. No transfers,
neighbor-list rebuilding or preparation are timed. The profiling sequence uses
internal tasks in the benchmark; it adds no library API.

## PME scaling: ranks 0–5 and derivative bundles

`benchmark_pme_scaling` benchmarks the public C++ `PreparedPlan` API. It sweeps
**number of sources** for Cartesian, packed symmetric Cartesian, and tesseral
moments at every rank from 0 through 5. CPU evaluations use double precision
and OpenMP/FFTW; GPU evaluations use **float throughout**, including moments,
positions, kernels, mesh storage, and cuFFT. Source and target positions coincide.

Each case measures three workloads:

- `gradient`: one potential-gradient evaluation (three output components).
- `independent_0_2`: potential, gradient, and Hessian computed by three separate
  prepared plans, timed together with one final synchronization.
- `bundle_0_2`: the same quantities computed by `SpatialDerivativeBundle<Base, 2>`
  in one prepared plan. The bundle stores ten unique components; the independent
  Cartesian Hessian stores nine entries, including symmetric duplicates.

Build a Release executable (rank 5 is included independently of the C ABI's
`LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER` setting):

```sh
cmake -S . -B build/bench-cuda \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DLIBEWALD_BUILD_BENCHMARKS=ON \
  -DLIBEWALD_ENABLE_OPENMP=ON -DLIBEWALD_ENABLE_FFTW=ON \
  -DLIBEWALD_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/bench-cuda --target benchmark_pme_scaling --parallel 2
build/bench-cuda/benchmark_pme_scaling \
  --sources 128,512,2048 --ranks 0,1,2,3,4,5 \
  --backend both --threads 4 --warmups 2 --repeats 7
python benchmark/plot_pme_scaling.py benchmark/results/pme_scaling.csv
```

Adjust the CUDA toolkit, host compiler, and architecture for your machine.
For a CPU-only build, set `LIBEWALD_ENABLE_CUDA=OFF` and use `--backend cpu`.
A quick smoke run is `--sources 16,32 --ranks 0,5 --warmups 1 --repeats 2`.
The program checks that OpenMP supplies the requested number of CPU threads.
High-rank CUDA compilation can take tens of minutes, especially Cartesian
rank-five derivative bundles. Separate rank translation units bound compiler
memory usage; subsequent runs reuse the executable.

The plotter writes `pme_gradient.png`, `pme_derivatives.png`, and
`pme_speedup.png`, with **number of sources on every x-axis**. Panels separate
rank and backend; colors distinguish representations. The derivative plot
uses solid bundle lines and dashed independent lines. Speedup is independent
median time divided by bundle median time; values above one favor bundling.
The CPU/GPU panels explicitly label their different precisions.

Timing includes the complete real-space, reciprocal-space, self, and zero-mode
evaluation and executor synchronization. Plans, allocation, neighbor-list
construction, transfers, and output validation are outside the timed interval.
The same static neighbor list is reused. These are steady-state timings, not
end-to-end molecular-dynamics step timings. The independent plans repeat source
spreading and forward transforms; the bundle can share that work. Independent
plans are destroyed before allocating the bundle to reduce peak memory.

The cubic cell length is `6 * cbrt(N / 32)`, giving constant density. A jittered
lattice gives reproducible separated positions in linear setup time. Unit-norm
random tesseral moments are expanded into mathematically equivalent Cartesian
and symmetric moments before precision conversion. Rank-zero charges are
neutralized. Conducting boundary conditions are used. The mesh is the next
even 2/3/5-smooth extent at least `2 * cell_length` (minimum 8), so mesh spacing
stays approximately constant as the source count grows. All runs use alpha 0.7,
real and reciprocal cutoffs 5, spline order 6, and neighbor skin 0.5. These are
fixed comparison settings, **not an equal-accuracy calibration across ranks**.

Every case checks the bundle against the independent outputs outside timing,
including packing Cartesian Hessians into their six unique entries. Nonfinite
outputs or relative L2 discrepancies above `1e-9` (CPU double) / `5e-3` (GPU float)
fail the run. This checks bundle consistency, not absolute Ewald accuracy or
CPU/GPU agreement. When both backends run, a separate `.accuracy.csv` file
records GPU-float versus CPU-double PME error per derivative order at every
source count. The timing CSV records the discrepancy, median/minimum time, precision,
source components, geometry, mesh, numerical parameters, repeats, and seed.
Rows are flushed after each completed case so partial runs remain inspectable.
The default source sweep is 128,512,2048; large Cartesian rank-five cases
use substantial memory (243 source components), so select counts appropriate
for the device.

Code organization:

- `benchmark_pme_scaling.cpp`: command-line validation and source/rank sweep.
- `pme_scaling/options.hpp`: defaults, numerical settings, rank entry points.
- `pme_scaling/data.hpp`: equivalent inputs and representation selection.
- `pme_scaling/evaluation.hpp`: host/device storage and prepared-plan wrapper.
- `pme_scaling/timing.hpp`: warmups, synchronized samples, median and minimum.
- `pme_scaling/cases.hpp`: the three workloads, validation, and CSV rows.
- `pme_scaling_rank.cpp.in`: tiny per-rank translation units generated by CMake.
- `plot_pme_scaling.py`: plotting saved measurements without rerunning them.

### Investigating float accuracy

Run a small diagnostic sweep separately from performance measurements:

```sh
build/bench-cuda/benchmark_pme_scaling --accuracy \
  --sources 16,32,128 --ranks 0,1,2,3,4,5 --backend both \
  --threads 4 --warmups 1 --repeats 2 \
  --output benchmark/results/pme_accuracy.csv
```

This also evaluates CPU float and a CPU double direct-Ewald reference, writing
`pme_accuracy.csv.accuracy.csv`. Each derivative order has its own relative L2,
maximum absolute error, and maximum reference magnitude. Compare CPU float and
GPU float with CPU double PME to assess precision/backend effects; compare
CPU double PME with CPU double direct to assess the mesh approximation at the
same cutoffs. The rank-five Hessian involves derivatives through total order
seven. Absolute errors alone can be misleading because high-order derivatives
have different magnitudes.

Accuracy mode is limited to 128 sources to keep the direct reference tractable,
requires a CPU reference, and records bundle discrepancies without applying the
normal bundle-consistency threshold. Nonfinite values still fail. Float/double
comparisons include rounding of positions, cell geometry, alpha, and moments,
not just arithmetic on exactly identical binary inputs. This is a deterministic
configuration study, not a worst-case error bound for arbitrary systems.

### Measured results (2026-12-14)

The commands above were run on an Intel Core i7-10750H (four OpenMP threads)
and NVIDIA GeForce GTX 1650 Ti (4 GB), with GCC 13, CUDA 12.4, and architecture
75 in a Release build. The performance sweep used two warmups and seven timed
repetitions, with no compiler running. CPU uses double and GPU uses float, so
their timing ratio includes a precision difference as well as a backend difference.
All 324 timing rows and 162 accompanying precision comparisons completed.

At 2,048 sources and multipole rank five:

| Representation | CPU gradient (ms) | GPU gradient (ms) | CPU bundle speedup | GPU bundle speedup |
| --- | ---: | ---: | ---: | ---: |
| Cartesian | 2409.94 | 412.36 | 1.23x | 1.66x |
| Symmetric | 86.23 | 24.00 | 1.99x | 2.26x |
| Tesseral | 104.60 | 14.58 | 1.63x | 2.07x |

Across all source counts, ranks, and representations, bundle speedups ranged
from 0.90–2.27x on CPU and 0.72–2.67x on GPU. Bundling is therefore not always
faster, particularly for small cases. Bundle versus independent relative L2
discrepancies stayed below 1.1e-7. The full timings are in
`results/pme_scaling.csv`; the plots are `results/pme_gradient.png`,
`results/pme_derivatives.png`, and `results/pme_speedup.png`.

The separate accuracy sweep covered 16, 32, and 128 sources, every rank and
representation, and each derivative order individually (810 comparisons):

| Comparison | Largest relative L2 error |
| --- | ---: |
| GPU float PME / CPU double PME | 2.30e-6 |
| CPU float PME / CPU double PME | 2.32e-6 |
| GPU float PME / CPU float PME | 3.25e-7 |
| CPU double PME / CPU double direct | 1.98e-5 |
| GPU float PME / CPU double direct | 1.98e-5 |

The largest float/double PME discrepancies occurred in the rank-five Cartesian
Hessian. Its GPU maximum absolute error was about 0.0128, against a maximum
reference magnitude of about 5,330; the relative L2 error was 2.30e-6.
In the larger performance sweep, the worst GPU-float / CPU-double PME error
was 4.18e-6 at 2,048 sources, also in the rank-five Cartesian Hessian.

These cases do **not** reproduce a severe high-rank float failure. The much
smaller GPU-float / CPU-float discrepancy suggests that most of the observed
float/double difference comes from precision and rounded inputs rather than
a CUDA-specific problem. Large absolute errors alone would overstate the
problem for these high-magnitude derivatives. This does not establish safety
for near-cancelling fields, close contacts, other units, or different Ewald
parameters. Raw diagnostic data are in `results/pme_accuracy.csv.accuracy.csv`.

### Preserved baseline and optimization comparisons

The original pre-fusion measurements are versioned in
`baselines/2026-12-14-before-fusion/`, including the CSVs, plots, logs, hardware,
commands, and SHA-256 checksums in `manifest.json`. Commit `7080f87` preserves
that benchmark implementation before the library optimization.

To compare a later run, use the same source counts, ranks, backends, thread
count, warmups, and repeats, then run:

```sh
python benchmark/compare_pme_scaling.py \
  benchmark/baselines/2026-12-14-before-fusion/pme_scaling.csv \
  benchmark/results/pme_scaling_after.csv \
  --output-dir benchmark/results/fusion_comparison
```

The script rejects mismatched cases or numerical/timing settings. It writes
`comparison.csv` and `pme_fusion_comparison.png`. Ratios above one mean the
new evaluation is faster. Solid lines show bundles; dashed lines show the
independent evaluations, which serve as controls because this optimization
changes only the bundle's real-space pair path. Differences in those controls
help assess run-to-run variability and possible compiler effects from the generic dispatch refactor. At the measured implementation commit, the operator interface remained a
fallback and numerical reference. The current kernel interface instead requires
direct pair evaluation and prepared reciprocal application; see `docs/kernels.rst`.


### Fused bundle results (2026-12-14)

These archived results measure commit `ecd6624`. The subsequent kernel-interface
cleanup makes direct pair evaluation and prepared reciprocal application
mandatory, including for independent derivatives. The saved timings remain a
historical comparison and are not measurements of that later interface change.

Branch `perf/fused-real-space-bundles`, implementation commit `ecd6624`, adds
kernel opt-ins for direct real-space evaluation, shared geometry preparation,
and shared source preparation. The generic dispatch does not depend on multipole
ranks or representations. Built-in multipole bundles contract unique derivatives
directly and pack each derivative result immediately, avoiding the live tuple of
operators. Cartesian source preparation preserves nonsymmetric and strided inputs.
The operator interface remains useful for custom kernels, inspection, reuse at a
fixed displacement with multiple sources, and as a numerical reference.

The full performance matrix was rerun with the original settings: 128, 512,
and 2,048 sources; ranks zero through five; all three representations; CPU double
with four threads and GPU float; two warmups and seven timed repeats. No compiler
ran during measurement. Because CPU timings differed from the historical run,
the preserved old executable was also rerun after the optimized measurements.
Both comparisons are archived; the following table uses that fresh repeat.
These are complete PME bundle timings for potential, gradient, and Hessian,
not isolated real-space timings.

At 2,048 sources and rank five:

| Representation | CPU before → after (ms) | CPU improvement | GPU before → after (ms) | GPU improvement |
| --- | ---: | ---: | ---: | ---: |
| Cartesian | 4084.78 → 1042.66 | 3.92x | 829.10 → 393.86 | 2.11x |
| Symmetric | 135.95 → 98.71 | 1.38x | 33.92 → 26.48 | 1.28x |
| Tesseral | 109.91 → 78.27 | 1.40x | 21.86 → 14.21 | 1.54x |

Against the original saved baseline, the corresponding CPU improvements are
4.81x, 1.45x, and 2.79x; GPU improvements are 2.10x, 1.28x, and 1.54x.
The CPU difference between baseline runs is material, especially for tesseral.
Across all 54 bundle cases per backend, median improvement versus the repeat
is 1.40x on CPU and 1.06x on GPU. Six cases per backend became slower:
CPU ratios reach 0.824x and GPU ratios 0.979x. Low-rank gains should therefore
not be generalized. Independent-evaluation control ratios have medians near
one but outliers remain; timing variation and compiler effects are not separated
by this experiment.

The optimized rank-five GPU bundles are 3.40x, 2.89x, and 3.19x faster than
computing the three derivatives independently at 2,048 sources. Across the
whole optimized matrix, bundle speedups range from 1.47–7.43x on CPU and
0.73–10.66x on GPU: some GPU cases still favor independent evaluation.

Static CUDA resource reports support the reduced-storage explanation:

| Rank-five representation | Registers before → after | Stack bytes/thread before → after |
| --- | ---: | ---: |
| Cartesian | 255 → 255 | 44,688 → 8,128 |
| Symmetric | 163 → 128 | 1,352 → 0 |
| Tesseral | 168 → 128 | 1,416 → 0 |

These are compiler-reported resources for the float bundle real-space kernel
(sm_75, external neighbor list, additive evaluation), not measured spill traffic
or a dynamic occupancy profile. Rank-five Cartesian still has substantial
stack requirements and is a candidate for further work.

Validation passed all 122 C++ test cases (68,708 assertions), including five new
tests covering generic non-multipole opt-ins, fallback and inheritance behavior,
exception propagation, all multipole representations, ranks zero through five,
float/double, strided sources, and nonsymmetric Cartesian moments. The optimized
performance sweep's bundle/independent relative L2 discrepancy stayed below
7.21e-7 for float and 1.28e-15 for double. The worst GPU-float / CPU-double PME
error was 4.12e-6 (original: 4.18e-6). In the separate 810-comparison accuracy
sweep, it was 2.19e-6; GPU-float / CPU-float was 2.73e-7, and GPU-float PME /
CPU-double direct was 1.99e-5. No severe high-rank float failure was reproduced
in these cases; changed contraction order does introduce small rounding changes.

Archived artifacts, including commands and SHA-256 manifests:

- Original: `baselines/2026-12-14-before-fusion/`.
- Fresh old-executable repeat: `baselines/2026-12-14-before-fusion-repeat/`.
- Optimized data, accuracy, tests, resources, and plots:
  `baselines/2026-12-14-after-fusion/`.
- `comparison_repeat.png` / `.csv` compare against the repeat;
  `comparison_original.png` / `.csv` retain the historical comparison.
- `pme_derivatives.png` and `pme_speedup.png` show optimized bundle versus
  independent evaluation, with number of sources on the x-axis.

## Optional real-space SIMD experiment

`benchmark_real_space_simd.cpp` compares scalar pair evaluation, scalar batch
control, and `SimdCoulombPotentialKernel` for float/double and batch sizes 8, 32,
and 128. It reports both already packed pair evaluation and complete real-space
neighbor traversal. Traversal timing includes scratch allocation, filtering,
gathering, and result accumulation; neighbor-list construction is excluded.
It checks numerical agreement and rotates measurement order across 15 samples.
Packed-pair measurements are always single-threaded; `traversal_threads` applies
only to traversal. This is a Coulomb real-space experiment, not an end-to-end PME benchmark.

With GCC 13 and Highway installed (including contrib math headers):

```sh
g++-13 -std=c++20 -O3 -DNDEBUG -march=native -ffp-contract=off -fopenmp \
  -Iinclude -I/path/to/highway/include \
  benchmark/benchmark_real_space_simd.cpp -o /tmp/benchmark-real-space-simd
/tmp/benchmark-real-space-simd 1 > benchmark/results/real_space_simd_1thread.csv
/tmp/benchmark-real-space-simd 4 > benchmark/results/real_space_simd_4threads.csv
```

Alternatively enable `LIBEWALD_ENABLE_HIGHWAY` and `LIBEWALD_BUILD_SIMD_BENCHMARK`,
set `CMAKE_PREFIX_PATH` to the Highway installation, and build
`benchmark_real_space_simd`. Target CPU flags are the caller's choice;
the library does not enable `-march=native` or fast-math automatically. Use
identical flags for all variants. The command above disables FMA contraction
and does not enable fast-math. Native vector widths on the initial AVX2 host
are four doubles and eight floats. The Highway implementation uses explicit
vector arithmetic for `erfc` and `exp`.
Highway may use explicit fused multiply-add instructions in its math routines
even with implicit FMA contraction disabled. Dispatch currently follows the
static compilation target.

The follow-up geometry experiment is archived in
`baselines/2026-12-14-real-space-geometry`. That archived version used direct
3x3 transforms and a squared-distance cutoff with a robust-norm boundary band.
The current implementation uses the squared cutoff directly; the historical
measurements remain unchanged. The archived transform-only build isolates
the coordinate-transform change.

`benchmark_real_space_multipoles_simd` compares scalar, scalar-batch control, and
Highway evaluation for ranks 0–5, Cartesian/symmetric/tesseral sources, and
float/double. Its x-axis is source count (256, 1024, 4096); batch size is 32 and
potential derivative order is zero. It reports packed pairs and full traversal,
using seven rotated samples of three evaluations per variant. Packed-pair timing
includes copying the component-major result into the output field. Moments are
random in each representation; use timings to compare methods within a
representation, not to compare the cost of the same physical moments across bases.

```sh
cmake -S . -B build/highway-experiment -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-march=native -ffp-contract=off" \
  -DCMAKE_PREFIX_PATH=/path/to/highway/install \
  -DBUILD_TESTING=OFF -DLIBEWALD_ENABLE_FFTW=OFF \
  -DLIBEWALD_ENABLE_HIGHWAY=ON -DLIBEWALD_BUILD_SIMD_BENCHMARK=ON
cmake --build build/highway-experiment --target benchmark_real_space_multipoles_simd -j 3
OMP_PROC_BIND=true OMP_PLACES=cores build/highway-experiment/benchmark_real_space_multipoles_simd 1 > multipoles.csv
```

The first argument selects traversal threads; an optional second argument selects
one of the source counts. Packed-pair work is always serial. Accuracy is measured
against the corresponding same-precision scalar kernel. More detailed accuracy
checks and the before/after Coulomb experiment are archived in
`baselines/2026-12-14-vector-erfc`.


### Reciprocal SIMD maps

With the optional Highway build enabled, build `benchmark_reciprocal_simd`.
It compares cached scalar and SIMD Fourier maps for rank-5 Cartesian, symmetric
and tesseral multipoles, with and without potential/gradient/Hessian bundles,
in float and double. It uses component-major interleaved complex storage as in
PME and checks numerical agreement before timing. Synthetic dense grids have
six of every seven modes active; sparse grids have 16 active modes per block of
64, exercising wholly inactive vector blocks.

```sh
cmake --build build/highway-experiment --target benchmark_reciprocal_simd
build/highway-experiment/benchmark_reciprocal_simd > reciprocal.csv
```

An optional argument selects 256, 4096 or 32768 modes. Reported times are medians
of seven rotated samples on one thread, with repetition counts calibrated to
at least 5 ms and compiler barriers between evaluations. Setup,
map preparation, FFTs, interpolation, direct structure factors and particle
projection are excluded. This isolates map application; its speedup is not an
end-to-end PME or direct-Ewald speedup. See the saved reciprocal SIMD baseline
for verification and measurements.

### SIMD interpolation

`benchmark_interpolation_simd` compares ordinary B-spline interpolation with
Highway SIMD across stencil points and across particles. It includes stencil
preparation and mesh reads, uses a 32³ complex mesh, and measures spline orders
4 and 6, float/double, and 1 or 10 output components. The source count varies
from 256 to 16,384. Ten components match a potential/gradient/Hessian bundle.
Build with the same `LIBEWALD_ENABLE_HIGHWAY` and
`LIBEWALD_BUILD_SIMD_BENCHMARK` options as the other SIMD benchmarks:

```sh
./build/highway-experiment/benchmark_interpolation_simd 1 > interpolation-1-thread.csv
./build/highway-experiment/benchmark_interpolation_simd 4 > interpolation-4-threads.csv
```

The argument is the OpenMP thread count. Each variant is calibrated to at least
5 ms per sample; the CSV reports the median of five rotated samples. Outputs
are checked against the ordinary implementation before timing and consumed
afterward. This isolates interpolation; FFTs, assignment and Ewald kernels are
excluded.

With FFTW enabled, `benchmark_interpolation_pme_simd` also measures the full
reciprocal stage and complete PME evaluation for a rank-five symmetric
potential/gradient/Hessian bundle. It holds the SIMD interaction kernel fixed
and changes only the interpolation policy. It uses a 32³ mesh, cubic splines,
256–4096 sources, FFTW with one FFT thread, and the requested OpenMP thread
count. Its complete evaluation uses all-pairs neighbor traversal, a 0.25 real
cutoff in a box of side 16, and includes self and zero-mode terms. Preparation
is excluded; reusable plans/workspaces are timed with five rotated samples
calibrated to at least 10 ms each.

### Reciprocal-phase diagnosis

`reciprocal_profile/` measures assignment, forward FFT, reciprocal maps, inverse
FFT and interpolation inside the actual `PreparedPlan` evaluation. Its Python
instrumenter generates a private header overlay; it does not add timing hooks
to the public library. See `reciprocal_profile/build.sh` for the diagnostic
builds and `reciprocal_profile/profile.cpp` for the controls. Both precisions use
rank-five symmetric potential/gradient/Hessian bundles on a 32³ mesh.

Each run compares separately prepared scalar/SIMD policies and a shared-plan
control that switches only gather. Raw CSVs contain every phase of every sample,
with equal repetition counts and alternating variant order. Use
`reciprocal_profile/summarize.py` to summarize them. These measurements diagnose
one CPU/compiler combination; narrower interpolation vectors on the same CPU
are a width experiment, not a substitute for measurements on another CPU.

### Double-precision assignment and native real storage

The PME interpolation benchmark accepts optional transform, source-count, and
precision arguments after the OpenMP thread count. Its defaults remain complex
transforms, the 256/1024/4096 sweep, and both precisions:

```sh
OMP_PROC_BIND=true OMP_PLACES='{2},{3},{4},{5}' taskset -c 2,3,4,5 \
  build/simd-double/benchmark_interpolation_pme_simd 4 real 4096 double
```

The CSV includes the transform. Compare the same FFT layout, thread count,
source count, and interpolation variant between revisions. Assignment scheduling
is shared by ordinary and SIMD kernels, so a change can accelerate every variant
without increasing the SIMD/scalar ratio. See
`baselines/2026-12-21-double-simd/` for the before/after measurements and build flags.

### Complete PME and neighbor reuse

`benchmark_complete_pme_simd` compares all-pairs and reusable Verlet rows using
one double-precision rank-five SIMD bundle plan. Arguments are
`[threads=4] [sources=4096] [real_cutoff=0.25] [complex|real=complex]`:

```sh
cmake --build build/simd-double --target benchmark_complete_pme_simd -j2
OMP_PROC_BIND=true OMP_PLACES='{2},{3},{4},{5}' taskset -c 2,3,4,5 \
  build/simd-double/benchmark_complete_pme_simd 4 4096 2 real
```

The mesh, accuracy settings, sources, exact cutoff and outputs are identical
between neighbor providers. The skin is 0.2. CSV rows retain all five samples
of real-space, reciprocal-space and complete evaluation, alternating provider
order. Construction and validity checks are reported separately, along with
candidate/accepted image counts and output discrepancies. Reuse timings exclude
construction; application timings must amortize rebuilds over their actual
frequency. See `baselines/2026-12-21-complete-pme/` for the measured comparison.

### Charge-only SIMD benefit

`benchmark_charge_pme_simd` measures charge potential and gradient at 512, 1024,
and 2048 particles, for spectral and mesh-weight differentiation. It compares
the ordinary optimized implementation, the SIMD kernel with ordinary
interpolation, SIMD gathering alone, and SIMD assignment plus gathering. All
variants use the same prepared Verlet rows, 32^3 grid, cubic interpolation and exact cutoffs.

```sh
cmake --build build/simd-double --target benchmark_charge_pme_simd -j2
OMP_PROC_BIND=true OMP_PLACES='{2},{3},{4},{5}' taskset -c 2,3,4,5 \
  build/simd-double/benchmark_charge_pme_simd 4 real 0
```

Arguments are `[threads=4] [real|complex=real] [trial=0]`. The trial rotates
sample order and reverses the case order on alternate runs. The CSV separates
real-space, reciprocal and complete evaluation. See
`baselines/2026-12-21-charge-pme/` for timings, repeat ranges, accuracy checks
and the exact workload; FFTW and compiler vectorization remain enabled in the
ordinary reference.

With SIMD interpolation selected, mesh-weight differentiation now uses a
vectorized differentiated assignment and gather. Compare `simd_kernel` with
`simd_gather` to isolate gathering, and `simd_gather` with `simd` to isolate
assignment while holding the real-space kernel fixed. Assignment gains include
exclusive ownership of x planes, which removes atomic updates, as well as SIMD
row arithmetic. The repeat measurements and separate reciprocal-stage profiles
are in `baselines/2026-12-21-mesh-differentiation-simd/` (gather-only snapshot) and
`baselines/2026-12-21-mesh-assignment-simd/` (assignment plus gather).
