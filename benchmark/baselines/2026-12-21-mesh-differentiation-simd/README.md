# SIMD gathering for mesh differentiation

This change adds a host Highway gather for `MeshDifferentiation::mesh_weights`,
selected by `SimdBSplineMeshInterpolation` and `SimdDynamicBSplineInterpolation`.
SIMD lanes cover z stencil samples. Separable x/y contractions reuse mesh loads
across derivatives, and the prepared sparse result map is applied once per
particle. The gain includes that contraction reorganization as well as SIMD.
Assignment, core Fourier-mode evaluation, FFTs and real-space kernels are
unchanged by this patch.

## Results

Four physical cores, real FFTs, mesh differentiation. Times are milliseconds.
The previous gather is represented by `simd_kernel`, which holds the SIMD
interaction kernel fixed and uses the ordinary differentiated interpolation.
Speedups are medians of five paired run ratios, so they need not equal the
ratio of the separately reported median times.

| Charges | Reciprocal, previous gather | Reciprocal, new gather | Speedup | Paired range |
|---:|---:|---:|---:|---:|
| 512 | 0.704 | 0.658 | 1.07× | 1.06–1.11× |
| 1024 | 0.898 | 0.810 | 1.12× | 1.10–1.12× |
| 2048 | 1.287 | 1.106 | 1.18× | 1.15–1.20× |

| Charges | Complete, ordinary | Complete, previous SIMD | Complete, new SIMD | Extra gain from gather | Total SIMD speedup |
|---:|---:|---:|---:|---:|---:|
| 512 | 1.917 | 1.451 | 1.380 | 1.04× | 1.39× |
| 1024 | 3.311 | 2.340 | 2.224 | 1.05× | 1.49× |
| 2048 | 6.156 | 4.182 | 3.967 | 1.06× | 1.55× |

On one core with real FFTs, the new gather improves reciprocal evaluation by **1.14×**, **1.22×**, **1.34×** at 512, 1024 and 2048 charges respectively.

The maximum scaled component error across all 7,560 uninstrumented samples was
**6.44e-15**, below the benchmark threshold of 2e-11. The error metric is
`abs(simd - scalar) / max(1, abs(scalar))`; potential and gradient components
are checked individually. This checks implementation agreement, not PME force
accuracy against an exact Ewald reference.

## Reciprocal phase profile

Separate three-trial instrumented measurement, four cores, real FFTs. The
following are median phase times in milliseconds; the paired speedups use
per-trial medians. `simd_kernel` is the previous gather path, `simd` the new one.

| Charges | Gather, previous | Gather, SIMD | Gather speedup | Assignment, SIMD | Forward + inverse FFTs, SIMD | Modes, SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.074 | 0.025 | 2.95× | 0.294 | 0.305 | 0.038 |
| 1024 | 0.141 | 0.043 | 3.27× | 0.429 | 0.303 | 0.039 |
| 2048 | 0.288 | 0.081 | 3.52× | 0.698 | 0.304 | 0.040 |

The optimized gather is now a small part of reciprocal evaluation. Assignment
is the largest remaining phase in this charge-only workload; FFT and mode costs
are essentially unchanged. Stage timings include instrumentation overhead and
are kept separate from the primary uninstrumented measurements.

## Measurement method

The charge benchmark compares three variants within one executable:

- `scalar`: ordinary kernel and interpolation.
- `simd_kernel`: SIMD interaction kernel, ordinary interpolation.
- `simd`: SIMD interaction kernel and SIMD interpolation.

For **mesh differentiation**, `simd_kernel / simd` isolates the new gather
path; both variants previously ran the same differentiated reciprocal code.
`scalar / simd` measures the full explicit-SIMD benefit, including the existing
real-space kernel improvement. Both retain compiler auto-vectorization and
FFTW's own vectorized transforms. Spectral rows are retained as a control.

Workload: double precision, charge potential plus gradient, 512/1024/2048
particles, neutral alternating charges and seeded positions, density 0.5,
32³ mesh, order-four splines, alpha 0.7, real cutoff 3, reciprocal cutoff 2.5.
Prepared Verlet neighbors use skin 0.3. Construction and neighbor rebuilding
are excluded. The final multiplication by charge to form forces is excluded.
The fixed mesh does not hold accuracy constant as particle count increases.

Hardware/compiler: Intel i7-10750H, AVX2 (four double lanes), GCC 13.1.0,
`-O3 -march=native -ffp-contract=off`, Highway 1.4.0, FFTW 3.3.10.
FFTW uses one thread; host work uses one or four physical cores, pinned to CPU
2 or CPUs 2–5. Frequency is not locked.

`measure.py` runs five process trials for each thread/layout configuration,
reversing configuration order on alternate trials. Each case warms all variants,
calibrates a common repetition count to at least 10 ms for the scalar variant,
and collects seven samples with rotating variant order. `summary.csv` reports
medians of per-trial medians and paired speedup ranges; raw samples and process
metadata are retained. Output agreement is checked before each case is timed.

`profile.py` creates a private instrumented include overlay and benchmark copy,
reuses the CMake compile/link commands, and records three additional four-core
real-FFT trials. These separate phase measurements are diagnostic and are not
mixed with the uninstrumented end-to-end timings.

## Reproduction

Use the SIMD-enabled `build/simd-double` configuration documented in
[the preceding baseline](../2026-12-21-double-simd/README.md).

```sh
cmake --build build/simd-double --target benchmark_charge_pme_simd -j 4
python3 benchmark/baselines/2026-12-21-mesh-differentiation-simd/measure.py
python3 benchmark/baselines/2026-12-21-mesh-differentiation-simd/profile.py
python3 benchmark/baselines/2026-12-21-mesh-differentiation-simd/summarize.py
```

Adjust pinned CPU IDs for a different machine. These measurements are not
portable performance guarantees.

## Correctness

- Full SIMD-enabled Release C++ suite: **164 cases, 521,787 assertions** passed;
  the public API check also passed.
- Focused native SIMD tests under AddressSanitizer and UndefinedBehaviorSanitizer:
  **2 cases, 173,600 assertions** passed. Leak detection was disabled because
  the sandbox does not support LeakSanitizer's thread inspection.
- Highway's scalar target (`HWY_COMPILE_ONLY_SCALAR`): the same **173,600
  assertions** passed, checking the one-lane fallback.
- Direct differentiated-gather tests compare with an independent term/point sum
  in float and double, through derivative order six. They cover odd/even spline
  orders, SIMD tails, real padding and complex imaginary slots filled with NaNs,
  small meshes with repeated periodic indices, skew cells, wrapped and unwrapped
  positions, multiple input channels, duplicate map terms, unused outputs,
  negative particle strides, padded tensor strides, subranges, empty ranges,
  empty maps, and both overwrite/add behavior.
- Prepared-plan tests compare ordinary and SIMD charge potential/gradient
  results for spectral and mesh differentiation, real and complex FFTs,
  reciprocal and complete evaluation, and fixed/runtime spline policies.
  Insufficient spline orders still fail at plan construction.

This is a host SIMD change; no GPU performance claim is made. The numerical
contraction order changes, so bitwise agreement is not expected.
