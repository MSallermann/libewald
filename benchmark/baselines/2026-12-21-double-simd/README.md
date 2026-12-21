# Double-precision host PME, 2026-12-21

Baseline: `5fd38e8`. The before/after binaries use identical GCC 13.1,
Highway 1.4.0, FFTW 3.3.10, and native AVX2 compilation on an Intel i7-10750H.
The baseline uses that commit's numerical headers with the extended benchmark
driver from this change, so both versions support the same FFT-layout options.

## Results

Double precision, Highway stencil interpolation, 4096 sources, rank-five
symmetric multipoles, and a 32^3 mesh. Times are medians of three run medians;
speedups are medians of the three paired before/after ratios.

| Physical cores | FFT layout | Reciprocal before → after (ms) | Reciprocal speedup | Complete before → after (ms) | Complete speedup |
| --- | --- | --- | --- | --- | --- |
| 1 | Complex | 58.17 → 55.63 | 1.05x | 464.83 → 460.41 | 1.01x |
| 1 | Real | 86.22 → 44.29 | 1.97x | 484.01 → 442.45 | 1.10x |
| 4 | Complex | 49.13 → 17.77 | 2.78x | 142.71 → 110.24 | 1.30x |
| 4 | Real | 35.37 → 15.07 | 2.39x | 128.59 → 108.73 | 1.18x |

Four-core reciprocal speedups ranged from 2.67–2.78x for complex storage and
2.24–2.43x for real storage. Complete-stage ranges were 1.27–1.32x and
1.18–1.19x, respectively. Single-core complex results overlap no improvement
(reciprocal 0.99–1.10x, complete 0.98–1.01x); that configuration has no clear
gain. Single-core real reciprocal speedups ranged from 1.85–1.98x.

The maximum normalized discrepancy between SIMD and ordinary interpolation
across the benchmark runs was 4.37e-16. This compares interpolation variants
within each executable; the separate assignment regression checks the new
scheduling against an independently accumulated serial reference.
All three interpolation variants and individual trials are retained in the CSVs.

## Changes

- Host spectral assignment splits component grids between workers when the
  source has at least as many components as workers. Each component sees all
  particles in their original order, using ordinary additions into its own
  grid. No per-worker mesh or extra evaluation allocation is introduced.
- Assignment, ordinary gather, and SIMD stencil gather address native padded
  FFT rows directly, avoiding repeated integer division in real transforms.
- The interpolation arithmetic and precision are preserved. Single-worker and
  small-source assignment retain their original scheduling. Mesh-weight
  differentiation and GPU assignment retain their original scheduling too.

These improvements benefit ordinary and Highway kernels. They are primarily
assignment and storage improvements, not a wider-vector or reduced-precision
implementation. The attempted complex-lane shuffle and cached-weight gather
experiments were not retained: the former regressed, and the cubic double
weight-cache result did not survive the scalar control.

## Measurement method

The existing PME benchmark prepares a rank-five symmetric multipole
potential/gradient/Hessian bundle, a 32^3 mesh, cubic interpolation, and 4096
sources. The interaction kernel is the same Highway implementation throughout.
Only evaluation is timed; plans, FFTs and workspaces are prepared beforehand.
FFTW uses one thread. Complete evaluation includes all-pairs real-space
traversal, self and zero-mode terms, with a 0.25 real cutoff in a box of side 16.
Thus its complete-stage result is specific to this workload and neighbor policy.

`measure.py` runs three independent before/after trials for each FFT layout and
OpenMP thread count, reversing configuration and executable order on alternate
trials. One-thread runs are pinned to CPU 2; four-thread runs to CPUs 2,3,4,5,
which are distinct physical cores here. Compilation and test runs are stopped
during measurement. The powersave governor and turbo remain enabled; frequency
is not locked and other system activity is not controlled.

Each executable internally reports the median of five rotated samples per
interpolation variant, calibrated to at least 10 ms per sample. Repetition
counts are calibrated separately, as in the existing benchmark. Every reported
run median is retained in `measurements.csv`; `runs.json` records run order,
commands, wall-clock times, and system load. `summary.csv` reports medians of
run medians and the median/range of paired speedups. Layouts and interpolation
variants are never pooled. Outputs are checked against ordinary interpolation
before timing, and results are consumed outside the timed interval.

## Reproduction

Configure the fresh build, adjusting dependency paths for another machine:

```sh
cmake -S . -B build/simd-double -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
  -DCMAKE_CXX_FLAGS='-march=native -ffp-contract=off' \
  -DCMAKE_EXE_LINKER_FLAGS='-Wl,--no-as-needed' \
  -Dhwy_DIR=/home/moritz/micromamba/envs/manim/lib/cmake/hwy \
  -DCMAKE_PREFIX_PATH=/home/moritz/micromamba/envs/common \
  -DLIBEWALD_ENABLE_HIGHWAY=ON -DLIBEWALD_BUILD_SIMD_BENCHMARK=ON \
  -DLIBEWALD_ENABLE_FFTW=ON -DLIBEWALD_ENABLE_CUDA=OFF \
  -DLIBEWALD_BUILD_C_API=OFF -DLIBEWALD_BUILD_PYTHON=OFF
cmake --build build/simd-double --target benchmark_interpolation_pme_simd -j3
```

The local `--no-as-needed` linker setting keeps the pthread dependency required
by this FFTW installation; it is not a library-wide build requirement.
`build_baseline.py` extracts that commit's complete numerical headers to a
private build directory, then reuses the benchmark's exact CMake compilation
and link commands. Only the numerical include directory and output paths
change. It shares the compiled FFTW backend, which is unchanged, and rejects
comparisons if its implementation differs from the baseline. This also keeps
language dialect, dependency macros, include paths, and linked libraries equal.
`manifest.json` records both commands.

```sh
python benchmark/baselines/2026-12-21-double-simd/build_baseline.py
python benchmark/baselines/2026-12-21-double-simd/measure.py \
  --before build/simd-double/pme-baseline-matched \
  --after build/simd-double/benchmark_interpolation_pme_simd
python benchmark/baselines/2026-12-21-double-simd/summarize.py
```

Use CPU IDs appropriate to the machine's physical-core topology. Timing results
are not portable performance guarantees.

## Validation

- Full Release SIMD-enabled C++ suite: 161 cases, 336,219 assertions passed;
  the public prepared-plan example also passed.
- Focused mesh tests with AddressSanitizer and UndefinedBehaviorSanitizer:
  11 cases, 72,083 assertions passed. Leak detection was disabled because
  LeakSanitizer cannot inspect threads in this sandbox.
- The new assignment test checks float/double, complex/real storage, empty
  inputs, negative particle strides, padded/interleaved tensor components,
  repeated periodic stencil indices, fixed/runtime spline policies, a generic
  trilinear policy, and 1/2/4 workers against an independent serial reference.
- CUDA 12.4 bridge compilation for `sm_75` passed. GPU runtime performance was
  not measured.
