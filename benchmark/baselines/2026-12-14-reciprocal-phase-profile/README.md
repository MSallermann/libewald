# Reciprocal-stage diagnosis

Follow-up to the interpolation experiment at base commit `1861cc1`.
Raw results from that experiment remain in `../2026-12-14-interpolation-simd/`.
This investigation profiles the actual `PreparedPlan::evaluate_into` pipeline.
It does not replace the pipeline with a separately implemented benchmark.

## Controlled measurements

- Intel Core i7-10750H, GCC 13, Highway 1.3, native AVX2 compilation,
  `-O3 -ffp-contract=off -fopenmp`; FFTW uses one FFT thread.
- 4096 sources, rank-five symmetric multipoles, potential/gradient/Hessian
  bundle, 32³ mesh, cubic interpolation. Numerical parameters and generated
  inputs match the preceding benchmark.
- One OpenMP thread pinned to CPU 2; four threads pinned to CPUs 2,3,4,5
  (distinct physical cores). `OMP_PROC_BIND=true` and explicit `OMP_PLACES`.
  CPU frequency is not locked; the system uses the powersave governor with
  turbo enabled. Absolute times should not be compared across historical runs
  as though hardware frequency and system activity were fixed.
- Three independent plan preparations per experiment, twelve paired samples
  per preparation, three evaluations per variant per sample. Variant order
  alternates. Both variants receive equal repetitions and warmup.
- `separate`: distinct scalar/SIMD interpolation policy types, plans and FFT
  buffers, as in the original benchmark. Plan creation order reverses between
  trials. Workspace allocations remain scalar-first.
- `shared`: one policy type, plan, workspace, FFT plans, buffers and output
  field. A runtime selector changes only gather. Both gathers use batches of
  32 particles; the scalar branch calls the existing ordinary particle gather.
  This controls for differences in allocation and compilation of other stages.
- Timers bracket assignment (including grid clearing), forward FFT, reciprocal
  maps, inverse FFT and interpolation in their original order. `other` is
  total minus timed stages, including validation and timer overhead. Outputs
  are checked and consumed outside timing. CPU operations complete synchronously.

Every sample and phase is retained, including variation and outliers. Means are
used for additive stage breakdowns; medians and per-trial results are also saved
for examining stability. Medians of separate phases need not sum to the median
of total time.

## Experiments

`native-{1,4}-threads.csv` uses the ordinary implementation and the new default
Highway interpolation. Cubic stencil SIMD has **four lanes for both precisions**:
float uses 128-bit vectors and double uses 256-bit vectors on this CPU. The
order-four stencil caps the float vector below AVX2's maximum eight float lanes.

`128-{1,4}-threads.csv` caps only interpolation vectors at 128 bits. Double
therefore uses two lanes; float still uses four. Interaction kernels, reciprocal
maps, FFT settings and all other compilation flags are unchanged. This tests
width sensitivity on the same CPU, not another architecture.

The diagnostic `no-autovec` build disables GCC loop and SLP auto-vectorization
only on the ordinary `gather_particle` function. Explicit Highway interpolation
retains its native width. This is an experiment, not a proposed compiler-specific
attribute for the public library.

## Assembly evidence

The ordinary baseline is already auto-vectorized. In the actual rank-five
bundle gather specialization:

- Float contains 32 static `vgatherqps` instructions, plus mask/packing work.
- Double has no hardware gather instructions in that function; it uses scalar
  loads and vector packing with packed-double arithmetic.

The original PME benchmark and the instrumented binary have the same function
sizes and vector-opcode counts for these ordinary gather specializations
(float 2331 bytes, double 1929 bytes). Counts refer to static instructions in the
function, not hardware performance counters or total dynamic instructions.
See `assembly-summary.json`.

## Reproduction

`benchmark/reciprocal_profile/build.sh` creates private include overlays and
builds the native, narrow and no-autovec diagnostic executables. Set
`HIGHWAY_PREFIX`, `FFTW_PREFIX`, `LIBEWALD_ARCHIVE`, `PROFILE_ROOT` or `CXX` if
needed. The instrumenter asserts that the expected pipeline statements occur
exactly once, so it fails rather than silently profiling a changed pipeline.
The production headers are untouched by instrumentation.

Example, adapting CPU numbers to the machine's actual core topology:

```sh
OMP_PROC_BIND=true OMP_PLACES='{2}' taskset -c 2 \
  /tmp/libewald-reciprocal-profile/profile-native 1 4096 3 > native-1-threads.csv
OMP_PROC_BIND=true OMP_PLACES='{2},{3},{4},{5}' taskset -c 2,3,4,5 \
  /tmp/libewald-reciprocal-profile/profile-native 4 4096 3 > native-4-threads.csv
```

Run the narrow binary in the same way. All final measurements run sequentially,
with compilation stopped. Use `benchmark/reciprocal_profile/summarize.py` to
summarize the raw CSVs. No second CPU was available or measured.

## Phase attribution: shared plan, one thread

Mean milliseconds across all 36 paired samples (108 evaluations per variant).
Means are additive; the small `other` contribution is included in totals.

| Phase | Float ordinary | Float Highway | Double ordinary | Double Highway |
|---|---:|---:|---:|---:|
| Assignment + clear | 45.13 | 45.09 | 63.08 | 63.66 |
| Forward FFT | 4.28 | 4.27 | 8.78 | 8.83 |
| Reciprocal maps | 0.73 | 0.73 | 1.70 | 1.70 |
| Inverse FFT | 2.02 | 2.03 | 3.98 | 4.05 |
| Interpolation | 18.95 | 4.05 | 6.15 | 6.17 |
| Total | 71.12 | 56.17 | 83.70 | 84.42 |

In double precision, assignment is about 75% of total time. The mean residual
slowdown is 0.72 ms, of which 0.58 ms is assignment; interpolation changes by
only 0.02 ms. The median double interpolation measurement is slightly faster
instead. This sign change between summary statistics underlines how small
the double effect is relative to the variation. Float saves about 14.9 ms
inside interpolation, which accounts for almost the entire total improvement.

## Stability of the earlier slowdown

The same original uninstrumented PME binary (SHA256 checked against the prior
archive) was rerun on the pinned core. At 4096 sources its double reciprocal
time changed from 81.05 to 82.26 ms, a 1.5% slowdown. The historical run was
51.94 to 55.52 ms, about 6.9%. Absolute times also changed considerably; CPU
frequency and system activity were not fixed across those runs.

The instrumented, separately allocated plans show both positive and negative
double total-time differences across independent preparations. With a shared
plan/workspace, the median total ratios are 0.996× (one thread) and 0.999×
(four threads): effectively flat. These measurements do not establish the
earlier ~7% figure as a stable SIMD interpolation regression. They also do not
prove that every residual difference is random noise: cache history, scheduling
and CPU frequency were not separately isolated.

## Vector-width control

| OpenMP threads | Double gather: ordinary / Highway, 4 lanes | Double gather: ordinary / Highway, 2 lanes |
|---|---:|---:|
| 1 | 1.012× | 0.731× |
| 4 | 1.073× | 0.895× |

Narrowing double interpolation hurts, even when normalized to its contemporaneous
ordinary baseline. It does not fix the reported slowdown. Float retains four
lanes in both builds, providing a useful unchanged-width control.

## Compiler control

| Precision | Default ordinary gather | Highway gather | Ordinary gather, auto-vectorization disabled | Highway in that diagnostic build |
|---|---:|---:|---:|---:|
| float | 18.39 ms | 3.85 ms | 5.26 ms | 3.54 ms |
| double | 6.08 ms | 6.01 ms | 8.86 ms | 5.93 ms |

Disabling only the ordinary gather’s auto-vectorization removes the gather
instructions and substantially speeds up its float implementation; it slows
the double implementation down. Relative to the contemporaneous Highway time,
the float advantage shrinks from 4.78× to 1.49×, while the double advantage
grows from 1.01× to 1.49×. This provides experimental support for GCC code
generation being a major reason for the float/double asymmetry. It does not
mean explicit SIMD has no benefit: Highway still wins against the diagnostic
scalar loop. Nor does it justify disabling auto-vectorization throughout the
library. A portable follow-up would restructure the ordinary loop and measure
the resulting generated code across compilers and CPUs.

## Validation and artifacts

All profiles check finite outputs and numerical agreement before timing.
Maximum normalized errors across the profiling runs are recorded in the raw
CSVs. There are no production algorithm changes in this investigation.
`phase-summary.csv` includes means, medians and ranges; `trial-totals.csv`
records native/narrow per-trial comparisons. `phase-breakdown.png` shows the
additive attribution and `controls.png` shows the width/compiler experiments.
The isolated compiler control was run with one OpenMP thread; native and
width experiments were run with both one and four threads.
