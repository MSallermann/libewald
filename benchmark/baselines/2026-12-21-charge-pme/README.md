# Charge-only PME: ordinary versus explicit SIMD, 2026-12-21

Double-precision charge sources, reporting potential and its three Cartesian
first derivatives (forces follow as `-q * gradient`; that final multiplication
is outside this benchmark). Spectral and mesh-weight differentiation are
compared against their own ordinary implementation, using identical inputs,
cutoffs, FFT layout, interpolation order, thread count and neighbor list.

## Results

Complete PME with native real FFT storage on four physical cores. Times are
medians of five run medians; speedups are medians of the five paired ratios.

| Particles | Derivatives | Ordinary (ms) | SIMD (ms) | Speedup | Paired range |
| --- | --- | --- | --- | --- | --- |
| 512 | Spectral | 2.344 | 1.777 | 1.31x | 1.30–1.35x |
| 512 | Mesh weights | 1.907 | 1.404 | 1.37x | 1.35–1.37x |
| 1024 | Spectral | 3.718 | 2.635 | 1.41x | 1.40–1.42x |
| 1024 | Mesh weights | 3.324 | 2.314 | 1.44x | 1.40–1.45x |
| 2048 | Spectral | 6.565 | 4.402 | 1.49x | 1.40–1.53x |
| 2048 | Mesh weights | 6.201 | 4.189 | 1.49x | 1.42–1.51x |

The principal gain is real-space evaluation (about 1.7x). The spectral
reciprocal stage improves by 1.04–1.11x; the mesh-weight reciprocal stage remains
essentially unchanged. Its complete-PME gain comes from the real-space SIMD
kernel. The kernel-only control and every stage are included in `summary.csv`.

### Stage speedups, four cores, real FFT

| Particles | Spectral real-space | Spectral reciprocal | Mesh-weight real-space | Mesh-weight reciprocal |
| --- | --- | --- | --- | --- |
| 512 | 1.73x | 1.04x | 1.72x | 1.00x |
| 1024 | 1.71x | 1.09x | 1.66x | 1.00x |
| 2048 | 1.69x | 1.11x | 1.71x | 1.01x |

### Thread-count and FFT-layout controls

Complete-PME paired speedups:

| Threads | FFT storage | Particles | Spectral | Mesh weights |
| --- | --- | --- | --- | --- |
| 1 | real | 512 | 1.50x | 1.49x |
| 1 | real | 1024 | 1.63x | 1.57x |
| 1 | real | 2048 | 1.66x | 1.57x |
| 4 | complex | 512 | 1.27x | 1.34x |
| 4 | complex | 1024 | 1.39x | 1.44x |
| 4 | complex | 2048 | 1.44x | 1.51x |
| 1 | complex | 512 | 1.56x | 1.49x |
| 1 | complex | 1024 | 1.65x | 1.59x |
| 1 | complex | 2048 | 1.66x | 1.64x |

All 7,560 samples completed. The maximum component-scaled discrepancy from
the ordinary path was 5.55e-15. Each case checks finite values and matches its
own differentiation method; the tolerance is 2e-11. Candidate image counts were
39,062 / 78,190 / 156,140 for 512 / 1024 / 2048 particles.

## Workload

- 512, 1024 and 2048 particles, with equal numbers of +1 and -1 charges.
- Cubic cells at fixed number density 0.5. Seeded uniform positions, seed 2026.
- 32^3 mesh, cubic B-spline interpolation, Ewald alpha 0.7, real cutoff 3.0,
  reciprocal cutoff 2.5. The mesh spacing varies with particle count; this is a
  fixed-grid SIMD comparison, not a constant-accuracy scaling study.
- Prepared Verlet rows, skin 0.3, reused unchanged by every variant. Neighbor
  construction and rebuild checks are outside evaluation timing.
- Both real and complex FFT storage; FFTW uses one thread in every run.
- The complete stage includes reciprocal, real-space, self and zero-mode terms,
  including per-evaluation real-space tile scratch allocation. Real-space and
  reciprocal stages are also timed separately.

The variants are:

| Variant | Interaction kernel | Interpolation |
| --- | --- | --- |
| `scalar` | `SpatialDerivativeBundle<SymmetricMultipoleKernel<0,0,double>,1>` | ordinary B-spline |
| `simd_kernel` | matching `SimdSymmetricMultipoleKernel` bundle | ordinary B-spline |
| `simd` | matching SIMD bundle | Highway stencil B-spline |

The ordinary path uses the same native `-O3` build and may use compiler
vectorization. The FFT library is identical in all variants. This measures the
benefit of opting into libewald's explicit Highway paths, not disabling every
SIMD instruction throughout the application.

Mesh-weight differentiation uses the common differentiated assignment/gather
implementation; it does not dispatch the ordinary stencil-SIMD gather hook.
The real-space SIMD kernel is available in both differentiation modes. The
SIMD wrapper was missing its exact-type mesh-decomposition declaration; this
change preserves that scalar metadata so mesh-weight plans can be constructed.
It does not introduce a new differentiated interpolation algorithm.

## Measurement method

Intel i7-10750H, GCC 13.1.0, Highway 1.4.0, FFTW 3.3.10, native AVX2 (four double
lanes), `-O3 -march=native -ffp-contract=off`, OpenMP, `gnu++20`. One-core runs
are pinned to CPU 2; four-core runs to 2,3,4,5, distinct physical cores. The
powersave governor and turbo are enabled; frequency is not locked. Compilation
and test runs finish before timing.

Five independent process runs per thread-count/FFT-layout configuration. Each
process runs seven samples per variant/stage, rotating variant order. Particle
count, differentiation-mode and process configuration order reverse on alternate
trials. Repetition counts are calibrated to at least 10 ms for the ordinary
path and shared across all three variants of the same case. Plans, workspaces,
and neighbor rows are prepared before timing. Results are consumed outside the
timed interval.

Scalar and SIMD output components are checked before timing in every case.
`max_scaled_error` is the maximum of `abs(simd-scalar)/max(1,abs(scalar))` over
potential and gradient components. Spectral and mesh-weight forces are distinct
discrete methods; this benchmark does not assert equality or equal force error
between those methods.

`measurements.csv` retains every sample; `runs.json` records commands, ordering,
timestamps and system load. `summary.csv` reports medians of run medians and
the median/range of paired ordinary/variant speedups. A speedup above 1 means
faster; these measurements are workload-specific.

## Reproduction

Use the native SIMD build configuration in `../2026-12-21-double-simd/README.md`:

```sh
cmake -S . -B build/simd-double
cmake --build build/simd-double --target benchmark_charge_pme_simd -j2
python benchmark/baselines/2026-12-21-charge-pme/measure.py
python benchmark/baselines/2026-12-21-charge-pme/summarize.py
```

A single run accepts `[threads=4] [real|complex=real] [trial=0]` and emits all
three particle counts and both differentiation methods. Adjust CPU pinning in
the measurement script for another machine. `manifest.json` records the build
commands and source/binary hashes.

## Validation

The full Release SIMD-enabled C++ suite passed: 163 cases and 352,663 assertions;
the public prepared-plan example also passed. The added regression constructs
scalar/SIMD charge potential/gradient plans with both differentiation methods
and FFT layouts, and compares reciprocal and complete results. Compile-time
checks cover mesh metadata on Cartesian, symmetric and tesseral SIMD wrappers.
