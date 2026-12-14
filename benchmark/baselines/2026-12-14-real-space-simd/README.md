# Optional real-space batching / SIMD prototype

Local measurements on an Intel i7-10750H, GCC 13, AVX2, without fast-math.
This covers Coulomb only. Each file contains 108 rows: float/double, 256/1024/4096
sources, batch sizes 8/32/128, three methods, and two measurement stages.
`traversal_threads` applies only to traversal; packed-pair measurements are serial.
See `manifest.json` for flags and `verification.txt` for correctness checks.

At 4096 sources/pairs and batch size 32:

| Precision | Packed-pair SIMD speedup (serial) | Full traversal SIMD speedup (1 thread) | Full traversal SIMD speedup (4 threads) |
|---|---:|---:|---:|
| double | 1.42x | 1.02x | 0.99x |
| float | 1.62x | 0.95x | 0.93x |

A value below 1 means slower. This is not a PME timing. SIMD accelerates the
already packed kernel, but the prototype does not deliver a consistent traversal
speedup. The scalar-batch control is about 1.47x faster for double traversal at
this size, and slightly slower for float. These comparisons show that batching
and SIMD effects must be measured separately; they do not establish the cause
of the traversal differences.

The executable contains AVX vector sqrt/divide instructions and calls scalar
`erfc`/`erfcf`. Improving vector transcendental evaluation and investigating
packing/application overhead are possible next experiments, not measured fixes.
All recorded outputs matched the same-precision scalar reference exactly under
these compilation flags. This is not a guarantee of bitwise identity on other
compilers or targets.

`speedup.png` plots the one-thread batch-size-32 results. Timings are local
measurements rather than confidence-bounded performance claims.

## Follow-up sampling profile

Gperftools at 500 Hz, 100 evaluations per variant, 4096 sources, double,
one thread, batch size 32. Neighbor construction was excluded from profiling.
The profile harness used the same seeded configuration and compiler flags plus
`-g` and `-lprofiler`. It visited 312,046 candidate images and accepted 231,574
pairs per evaluation. Text profiles are saved alongside the timings.

For SIMD traversal (1219 samples), cumulative sample shares were approximately:

- Periodic coordinate transforms and wrapping: 39.5%.
- Cutoff norm (`hypot(hypot(x,y),z)`): 32.3%.
- Batch kernel evaluation: 13.4%, including about 11% in scalar erfc evaluation.

These are sampling estimates, not additive stage timings from instrumentation.
The dominant costs in this case are periodic geometry and cutoff evaluation.
Halving the measured kernel portion alone would yield only about 7% overall
speedup if everything else stayed fixed. Potential next steps are a numerically
sound squared-distance cutoff test and batching the coordinate transforms;
neither change was implemented as part of this prototype.
