# Complete double-precision PME, 2026-12-21

This follow-up compares against the **already optimized reciprocal implementation**
from `../2026-12-21-double-simd/`. Both executables retain those assignment and
storage improvements. The only numerical implementation difference is
`visit_real_space_pairs`: the baseline uses `real_space.hpp` from `5fd38e8`, which
was unchanged during the preceding reciprocal optimization.

## Results

Four physical cores, double precision, 4096 sources. Times are medians of three
run medians. Code speedups are medians of paired before/after ratios; reuse
speedups compare the new all-pairs time with Verlet evaluation plus its validity
check. Construction is excluded from the reuse column and accounted for below.

| Cutoff | FFT | Previous all-pairs (ms) | New all-pairs (ms) | Code speedup | Reused Verlet (ms) | Reuse speedup vs new all-pairs |
| --- | --- | --- | --- | --- | --- | --- |
| 0.25 | Complex | 117.76 | 84.21 | 1.39x | 13.48 | 6.24x |
| 0.25 | Real | 117.40 | 84.43 | 1.41x | 13.13 | 6.42x |
| 2.0 | Complex | 145.50 | 111.68 | 1.32x | 39.25 | 2.84x |
| 2.0 | Real | 141.81 | 110.91 | 1.27x | 37.20 | 2.98x |

At cutoff 0.25, paired code speedups range from 1.39–1.40x (complex) and
1.39–1.42x (real). At cutoff 2.0, the ranges are 1.22–1.32x and 1.19–1.30x.
Single-core complex complete evaluation at cutoff 0.25 improves from 509.70 to
369.53 ms (median paired speedup 1.45x; range 1.22–1.49x). The new traversal is
an additional improvement on top of the preceding reciprocal optimization.

### Real-space stage

For the four-core complex-FFT configuration, the separately timed real-space
stage improves as follows (speedups here are ratios of median times):

| Cutoff | Previous all-pairs (ms) | New all-pairs (ms) | Real-space speedup |
| --- | --- | --- | --- |
| 0.25 | 104.44 | 70.51 | 1.48x |
| 2.0 | 127.06 | 93.09 | 1.36x |

This is a traversal/periodic-geometry improvement. The SIMD pair-interaction
arithmetic is unchanged. With the existing Verlet list, there is no clear
additional kernel-level gain: its real-space stage measures 0.207 → 0.206 ms
at cutoff 0.25 and 22.47 → 22.94 ms at cutoff 2.0. Selecting that existing
provider supplies the larger reuse gains reported above.

For cutoff 0.25, all-pairs scans 16,777,216 candidate images for 244 accepted
interactions. The Verlet list stores 5,650 candidates. At cutoff 2.0, it stores
186,268 candidates for 137,264 accepted interactions. The maximum measured
discrepancy between provider outputs is zero in all 30 runs, with componentwise
checks as well as a reported global normalized error.

### Construction and amortization

On four cores, median list construction takes 113–123 ms, and a validity check
takes 0.018–0.024 ms. Based on these medians, reuse pays for construction after
two evaluations compared with the new all-pairs path. Rebuilding every evaluation
does **not** give the reuse speedups in the table.

With one build per 20 evaluations, the estimated average complete cost is
19.16 ms (complex) or 19.28 ms (real) at cutoff 0.25, including construction and
validity checks: about 4.4x faster than the new all-pairs path. At cutoff 2.0,
the corresponding estimates are 45.38 and 43.36 ms, about 2.5x faster.
These are amortization estimates for fixed-position measurements, not timings
of a moving-particle trajectory. The application controls the actual rebuild
frequency through displacement, cell and cutoff changes.

## Implementation

All-pairs traversal now walks sources and their translations directly. It avoids
integer division/modulo to decode every neighbor entry and computes periodic
wrapping once per source rather than once per image. Source/image visitation and
accumulation order are preserved. Partitioned device rows and caller-supplied
neighbor rows keep indexed traversal.

The larger application-level opportunity is the existing Verlet neighbor list.
Both providers apply the same exact cutoff; the list stores only candidates
within cutoff plus skin. This is a usage improvement, not a new neighbor-list
algorithm. Its current construction still searches all pairs. Rebuilding every
step can be slower than all-pairs evaluation, so construction, validity checks,
and evaluation are reported separately.

## Workload and measurement

The new `benchmark_complete_pme_simd` uses one prepared Highway stencil plan,
4096 sources, a rank-five symmetric multipole potential/gradient/Hessian bundle,
a 32^3 mesh, cubic interpolation, and one FFTW thread. Positions, source values,
cell (side 16, xy skew 0.7), and random seed match the preceding benchmark.
Double precision and the same exact cutoff are used by both providers. We
measure cutoff 0.25 to match that workload and cutoff 2.0 to exercise more
accepted interactions. Verlet skin is 0.2 in both cases.

Plan/workspace preparation is outside timing. Complete evaluation includes
reciprocal, real-space, self and zero-mode contributions, including any
per-evaluation real-space tile scratch allocation. Stored positions remain fixed
during reuse measurements. Actual movement/rebuild frequency must be measured
in the application; amortized figures assume the stated reuse count.

Each process emits five samples per stage/provider, alternating provider order.
The script runs three independent before/after trials, reversing executable and
configuration order in alternate trials. Single-core runs use CPU 2; four-core
runs use CPUs 2,3,4,5 (distinct physical cores). Compiler/test work finishes
before timing. The powersave governor and turbo remain enabled and frequency
is not locked. The hardware/compiler/dependency settings are unchanged from the
preceding report: Intel i7-10750H, GCC 13.1, Highway 1.4.0, FFTW 3.3.10,
`-O3 -march=native -ffp-contract=off`, OpenMP, and `gnu++20`.

`measurements.csv` retains every sample. `runs.json` records exact commands,
ordering, timestamps and load averages. `summary.csv` contains medians of run
medians. `comparisons.csv` reports paired code speedups and lifecycle estimates.
Neighbor-provider outputs are checked component by component before timing;
the exact evaluation cutoff is never reduced to obtain a faster result.

## Reproduction

Use the build configuration in `../2026-12-21-double-simd/README.md`, then:

```sh
cmake -S . -B build/simd-double
cmake --build build/simd-double --target benchmark_complete_pme_simd -j2
python benchmark/baselines/2026-12-21-complete-pme/build_before.py
python benchmark/baselines/2026-12-21-complete-pme/measure.py
python benchmark/baselines/2026-12-21-complete-pme/summarize.py
```

The baseline script uses the current target's exact CMake compile/link commands
with a private include overlay for the old real-space header. It records those
commands in `build/complete-pme/before-commands.json`. Adjust pinned CPU IDs in
the measurement script for another machine. These results are workload-specific.

## Validation

- Full Release SIMD-enabled C++ suite: 162 cases, 351,543 assertions passed;
  the public prepared-plan example also passed.
- Focused AddressSanitizer/UndefinedBehaviorSanitizer real-space tests: 5 cases,
  15,336 assertions passed. Leak detection was disabled because LeakSanitizer
  cannot inspect threads in this sandbox.
- The new regression compares the complete visitation sequence and exact image
  coordinates against the original indexed enumeration for float/double,
  single/multiple periodic images, skew and left-handed cells, negative particle
  strides, unwrapped/coincident particles, and 1/2/7-way row partitioning.
- CUDA 12.4 `sm_75` C bridge compilation passed. No GPU runtime measurements.
