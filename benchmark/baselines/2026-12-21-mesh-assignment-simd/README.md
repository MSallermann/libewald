# SIMD assignment for mesh differentiation

The host differentiated assignment path now owns disjoint x-plane ranges per
worker and updates z rows with Highway SIMD. Every mesh value has one writer,
so the assignment avoids atomic updates. Each slab scans the source particles,
forms the stencil, and contracts the source map only for intersecting particles.
Source-side integration-by-parts signs are applied once. Separable x/y
contractions feed the z vectors. Wrapped rows and tails use scalar additions
so repeated periodic indices remain correct on meshes smaller than the stencil.

This path is selected by `SimdBSplineMeshInterpolation` and
`SimdDynamicBSplineInterpolation` with `MeshDifferentiation::mesh_weights`.
Both axis policies use stencil lanes. No evaluation-time allocations or
particle-sized caches are introduced. Slabs trade repeated stencil construction
for independent writes, so scaling depends on grid shape, worker count and
particle distribution. Sparse high-order maps and multiple core channels are
supported, but the timing workload below is charge-only.

The gain includes slab ownership, separable source contractions and vectorized
updates; it is not a measurement of vector arithmetic alone. Spectral
assignment, reciprocal modes, FFTs, differentiated gathering and real-space
kernels are unchanged by this patch.

## Results

Four physical cores, real FFTs, mesh differentiation. Times are milliseconds.
The preceding path already has SIMD gathering; these incremental speedups are
`simd_gather / simd`, isolating assignment. Speedups are medians of five paired
run ratios and need not equal ratios of the separately reported median times.

| Charges | Reciprocal, preceding path | Reciprocal, SIMD assignment | Assignment change speedup | Paired range |
|---:|---:|---:|---:|---:|
| 512 | 0.694 | 0.592 | 1.17× | 1.16–1.22× |
| 1024 | 0.872 | 0.668 | 1.31× | 1.26–1.40× |
| 2048 | 1.169 | 0.822 | 1.48× | 1.42–1.62× |

| Charges | Complete, ordinary | Complete, preceding SIMD | Complete, new SIMD | Assignment change speedup | Total SIMD speedup |
|---:|---:|---:|---:|---:|---:|
| 512 | 2.027 | 1.404 | 1.359 | 1.05× | 1.49× |
| 1024 | 3.603 | 2.522 | 2.286 | 1.10× | 1.59× |
| 2048 | 6.446 | 4.175 | 3.818 | 1.09× | 1.67× |

Reciprocal speedup from assignment across all measured configurations:

| Workers | FFT layout | 512 charges | 1024 charges | 2048 charges |
|---:|---|---:|---:|---:|
| 1 | real | 1.11× | 1.20× | 1.35× |
| 1 | complex | 1.03× | 1.05× | 1.09× |
| 4 | real | 1.17× | 1.31× | 1.48× |
| 4 | complex | 1.15× | 1.31× | 1.50× |

Complete-PME differences are smaller and noisier than the reciprocal-stage
differences; all per-configuration paired ranges remain in `summary.csv`.
The maximum recorded scaled component error was **5.66e-15**, below the
benchmark threshold of 2e-11. The metric is
`abs(simd - scalar) / max(1, abs(scalar))` for each potential/gradient component.
This verifies implementation agreement, not force accuracy against exact Ewald.

## Assignment phase profile

Separate three-trial instrumented measurement, four cores, real FFTs. Times
include mesh clearing. `simd_gather` uses the preceding atomic assignment;
`simd` uses exclusive x-plane ownership and vectorized row updates.

| Charges | Previous assignment (ms) | SIMD assignment (ms) | Assignment speedup | New forward + inverse FFTs (ms) | New gathering (ms) |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.356 | 0.219 | 1.62× | 0.413 | 0.030 |
| 1024 | 0.542 | 0.278 | 1.96× | 0.416 | 0.058 |
| 2048 | 0.907 | 0.390 | 2.32× | 0.415 | 0.107 |

Modes, FFTs and gathering have essentially unchanged phase costs within these
paired runs. Instrumented timings are diagnostic and are not pooled with the
primary uninstrumented end-to-end measurements.

## Measurement method

`benchmark_charge_pme_simd` now includes four same-executable variants:

- `scalar`: ordinary kernel and interpolation.
- `simd_kernel`: SIMD kernel with ordinary interpolation.
- `simd_gather`: SIMD kernel and differentiated SIMD gathering, with the
  assignment hook disabled. This represents the preceding gather-only path.
- `simd`: SIMD kernel, assignment and gathering.

For mesh differentiation, `simd_gather / simd` isolates the assignment change;
`scalar / simd` measures the accumulated explicit-SIMD benefit. Compiler
vectorization and FFTW's vectorized transforms remain enabled in every variant.

Workload: double precision, charge potential plus gradient, neutral alternating
charges and seeded positions, 512/1024/2048 particles at density 0.5, 32³ mesh,
order-four splines, alpha 0.7, real cutoff 3, reciprocal cutoff 2.5. Prepared
Verlet neighbors use skin 0.3. Construction and neighbor rebuilding are excluded,
as is the final charge multiplication to form forces. Fixed mesh dimensions do
not hold accuracy constant as particle count increases.

Hardware/compiler: Intel i7-10750H, AVX2 (four double lanes), GCC 13.1.0,
`-O3 -march=native -ffp-contract=off`, Highway 1.4.0, FFTW 3.3.10.
FFTW uses one thread. Host work uses one or four physical cores pinned to CPU
2 or CPUs 2–5. Frequency is not locked.

Five process trials cover each thread/layout configuration; configuration order
is reversed on alternate trials. Each case warms all variants, calibrates a
shared repetition count to at least 10 ms for the scalar variant, and rotates
variant order across seven samples. Summary times are medians of per-trial
medians; speedups are medians of paired per-trial ratios, with ranges retained.
Raw measurements and process metadata are saved. Three additional instrumented
four-core real-FFT trials measure reciprocal phases separately; those timings
are not pooled with the primary results.

## Reproduction

Use the SIMD-enabled `build/simd-double` configuration documented in
[the earlier baseline](../2026-12-21-double-simd/README.md).

```sh
cmake --build build/simd-double --target benchmark_charge_pme_simd -j 4
python3 benchmark/baselines/2026-12-21-mesh-assignment-simd/measure.py
python3 benchmark/baselines/2026-12-21-mesh-assignment-simd/profile.py
python3 benchmark/baselines/2026-12-21-mesh-assignment-simd/summarize.py
```

Adjust pinned CPU IDs for a different machine. Timing results are not portable
performance guarantees.

## Correctness coverage

Full SIMD-enabled Release C++ suite: **165 cases, 698,523 assertions** passed.
The public API check passed as well.

The new assignment test checks float/double, fixed/runtime spline policies,
both SIMD-axis settings, derivatives through order six, source-side parity,
duplicate source-map terms, six strided input components and two core channels.
It includes negative particle strides, padded component strides, skew cells,
clustered/coincident and unwrapped positions, real/complex FFT storage, odd and
even spline orders, SIMD tails, and meshes smaller than the stencil in every
axis. Padding and imaginary values are protected by sentinels. An independent
term/point sum supplies the numerical reference.

One, two and four workers produce **bitwise-identical assigned meshes** in the
tests. Empty source ranges, empty maps and empty slabs add nothing; repeated
assignment calls accumulate correctly. Sanitizer and Highway scalar-target
runs each pass **176,736 assertions** for assignment, with OpenMP enabled.
Leak detection is disabled for the sanitizer run because LeakSanitizer cannot
inspect threads in this sandbox. GPU performance is not measured.
