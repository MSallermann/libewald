# Faster periodic geometry and cutoff checks

Baseline: `afc799e` on `perf/optional-kernel-simd`. Same Coulomb benchmark, inputs, and compiler flags as the initial SIMD experiment. Timings include the complete real-space traversal and scratch allocation, but exclude neighbor-list construction. This does not measure full PME.

## Results

4096 sources, batch size 32, SIMD Coulomb kernel:

| Precision | Threads | Before (ms) | After (ms) | Speedup |
|---|---:|---:|---:|---:|
| double | 1 | 72.104 | 25.435 | 2.83x |
| float | 1 | 36.154 | 26.536 | 1.36x |
| double | 4 | 12.305 | 4.683 | 2.63x |
| float | 4 | 6.528 | 5.277 | 1.24x |

One-thread comparisons use the saved initial baseline. Four-thread comparisons use a fresh repeat of the unchanged baseline executable after measuring the optimized version. Raw timings, the transform-only ablation, and all comparisons are included. `traversal.png` plots the batch-size-32 SIMD traversal timings; `comparison.csv` also includes scalar controls and all batch sizes.

Both changes apply to scalar as well as batched traversal. With four threads and 4096 sources, the scalar kernel improves from 12.415 to 4.946 ms in double and 6.076 to 5.573 ms in float. The transform-only experiment benefits double much more than float; the squared-distance cutoff contributes to both.

## Implementation and verification

- PeriodicCell uses fixed-index 3x3 matrix-vector products with the original accumulation order instead of an indirect contraction layout.
- The spherical cutoff normally compares squared distances. A 16-epsilon boundary band retains the old hypot-based decision; extreme cutoff magnitudes also use the robust norm.
- All recorded benchmark outputs match the same-precision scalar reference exactly under these flags. Focused comparisons check the old geometry operations directly, including skew cells, extreme scales, and cutoff boundaries. See geometry_checks.txt and verification.txt.
- All 124 existing CPU cases, the public API example, and all three CUDA targets passed. No new regression tests were added.

## Follow-up profile

Gperftools at 500 Hz, 100 evaluations per variant, 4096 sources, double, one thread, batch size 32. Candidate and accepted image counts remain 312046 and 231574, matching the old profile. Neighbor construction was excluded.

In the optimized SIMD profile (628 samples), periodic conversion/wrapping accounts for about 25% of samples, the cutoff predicate about 9%, and erfc evaluation about 31% including its callees. No samples landed in hypot. These are sampling estimates; they are not timings to subtract across runs. Text profiles are saved alongside the benchmark results.

Only the geometry implementation changed in this follow-up. There is still no approximation to erfc, fast-math requirement, or SIMD-valued tensor type. The current SIMD kernel remains a Coulomb prototype.
