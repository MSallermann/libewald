# Highway mesh interpolation experiment

Base commit: `1861cc1` on `perf/optional-kernel-simd`. The earlier real-space,
derivative-bundle and reciprocal-map work was committed before this experiment.

## Implementation

`SimdBSplineMeshInterpolation<Order, Real, Axis>` opts into the general
`BatchedMeshInterpolation` capability. The public gather and host prepared-plan
gather share the same batch dispatch. Interaction kernels need no changes.
`SimdDynamicBSplineInterpolation<Real, Axis>` selects orders 1–8 at runtime.

The default `stencil` axis loads adjacent z samples from the interleaved complex
mesh. It carries independent z lanes through the x/y contractions and reduces
once per vector block. Wrapped rows load exactly the periodic stencil indices,
including repeated indices on very small grids. The alternative `particles`
axis uses one particle per lane and gathers mesh values into scalar-backed
arrays before vector arithmetic. Stencil preparation is shared across all
result components in both cases. Scalar tails handle incomplete vectors.
There is no speed-based or numerical-compatibility fallback.

## Measurements

All final runs are sequential, with compilation and verification finished.
GCC 13, Release/native target, `-ffp-contract=off`, Highway 1.3.0. Highway uses
its static target; no runtime ISA dispatch. The ordinary baseline still permits
compiler auto-vectorization. The experiment changes only interpolation.

- `gather-{1,4}-threads.csv`: 32³ mesh, random positions, float/double,
  spline orders 4/6, 1/10 output components, 256–16,384 sources. Includes stencil
  preparation and interpolation, excludes other PME work. Ten components match
  a potential/gradient/Hessian bundle. Five rotated samples, independently
  calibrated to at least 5 ms each; reports medians.
- `pme-{1,4}-threads.csv`: rank-five symmetric SIMD multipoles with a
  potential/gradient/Hessian bundle, cubic interpolation, 32³ mesh,
  256–4096 sources. The same SIMD kernel is used for every interpolation policy.
  Reports the complete reciprocal stage (assignment, FFTs, maps, interpolation)
  and the complete Ewald evaluation including real space, self and zero mode.
  FFTW uses one FFT thread; other stages use the specified OpenMP thread count.
  Plans/workspaces are prepared once outside timing. Five rotated samples,
  calibrated to at least 10 ms each.

PME uses a tilted box with diagonal 16, alpha 0.7, reciprocal cutoff 2.5 and
real cutoff 0.25. Complete evaluation uses all-pairs neighbor traversal, so its
scaling is not representative of a production cell-list workload. Its short
real cutoff was chosen to expose interpolation costs while retaining the full
pipeline. These are performance comparisons at identical numerical settings,
not an assessment of PME discretization accuracy.

The benchmark checks outputs before timing, checks additive PME writes, places
compiler fences between repetitions, and consumes every output afterward.
Saved plots use **number of sources** as the x-axis. Speedup is ordinary-policy
time divided by SIMD-policy time; values below one indicate a slowdown.

## Verification

- ASan/UBSan: fixed spline orders 1–8, float/double, both SIMD axes,
  particle counts 0–37, arbitrary subrange starts, tails, overwrite/add,
  tilted cells, periodic wrapping and grids smaller than the spline.
- Multidimensional result views include negative particle strides, transposed
  component axes, padding and untouched guards.
- Forced Highway scalar target passes the same check.
- Public runtime-order gather verified with SoA fields and a custom real-only
  mesh buffer; the same consumer is built against the installed package.
- PME comparisons cover rank-five derivative bundles and both precisions.
- Existing CPU C++ and public-API tests are run after the shared-dispatch change.
- The ordinary CUDA prepared-kernel model compiles with NVCC 12.4. No CUDA
  runtime behavior was changed or benchmarked here.

The standalone verification sources are archived here; no regression tests were
added to the project suite. The sanitizer check's largest absolute differences
were 2.98e-7 (float) and 6.66e-16 (double), for mesh values in [-1,1].

## Reproduction

Build the two targets `benchmark_interpolation_simd` and
`benchmark_interpolation_pme_simd` with `LIBEWALD_ENABLE_HIGHWAY=ON`,
`LIBEWALD_BUILD_SIMD_BENCHMARK=ON` and `LIBEWALD_ENABLE_FFTW=ON`.
Use `-march=native -ffp-contract=off` and Release optimization. Run each executable
with argument `1` or `4` for its OpenMP thread count, redirecting stdout to the
corresponding CSV. The gather-only target does not require FFTW.

Run `python plot.py` in this directory to regenerate the PNG figures.

## Results at 4096 sources

Default stencil SIMD versus ordinary interpolation; larger than 1 is faster.

| Precision | Threads | Gather, order 4 / 10 components | Reciprocal stage | Complete PME |
|---|---:|---:|---:|---:|
| float | 1 | 3.888× | 1.254× | 1.036× |
| float | 4 | 4.288× | 1.103× | 1.037× |
| double | 1 | 1.038× | 0.935× | 0.986× |
| double | 4 | 1.072× | 0.955× | 0.983× |

Float interpolation benefits substantially in isolation. Double gains are much
smaller; the end-to-end measurements include slowdowns. FFTs, assignment and
all-pairs traversal dominate much of the complete evaluation. These results
do not justify enabling SIMD interpolation unconditionally for every workload.
The policy remains an explicit opt-in. The particle axis also has slow cases;
consult the CSVs and plots for the full comparison.

## Follow-up diagnosis

The [reciprocal phase profile](../2026-12-14-reciprocal-phase-profile/README.md)
adds repeated stage timings, a shared-plan control, vector-width experiments
and a compiler auto-vectorization control. The original roughly 7% double
reciprocal slowdown was not stable in those repeats; the shared-plan result
was nearly flat. Much of float's large advantage is specific to GCC's
auto-vectorized ordinary gather on this CPU. The historical data above are
preserved; use the follow-up report for the diagnosis.
