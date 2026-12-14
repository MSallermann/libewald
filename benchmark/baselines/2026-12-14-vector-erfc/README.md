# Highway vector erfc and real-space multipoles

CPU experiment on `perf/optional-kernel-simd`, Intel i7-10750H (AVX2), GCC 13.
Highway 1.3.0, commit `ac0d5d297b13ab1b89f48484fc7911082d76a93f`.
Compilation: Release, `-march=native -ffp-contract=off`, no fast-math.
Highway math uses explicit FMA instructions. Static target dispatch; runtime CPU
selection is not enabled. Ordinary kernels and tensors have no Highway dependency.

## Measurements

- `before_*.csv`: previous experimental-SIMD Coulomb kernel, whose `erfc` calls
  scalar libm. Includes the direct squared cutoff requested after `a5775c2`.
- `after_*.csv`: Highway Coulomb with direct vector erfc. Identical traversal and
  benchmark inputs; the comparison includes the backend change as well as erfc.
- `multipoles_*_threads.csv`: scalar, scalar-batch control, and Highway kernels;
  ranks 0–5, derivative order zero, three source representations, float/double.
  Source counts 256/1024/4096, preferred batch size 32.
- Packed pairs are serial in every run. Traversal uses the indicated thread count.
  Neighbor construction is excluded. Multipole packed-pair timing includes the
  copy from component-major scratch to the result field.
- Fixed density 0.5, alpha 0.7, cutoff 3, neighbor skin 0.3, deterministic seed 2026.
  Coulomb uses 15 rotated samples of 10 evaluations; multipoles use 7 of 3.
  Reported times are medians. `OMP_PROC_BIND=true OMP_PLACES=cores`.
- SIMD and scalar kernels evaluate the same source moments within each case.
  Sources in different representations are randomly generated separately; cross-
  representation timings are not measurements of identical physical moments.
- These are CPU real-space measurements, not full PME or GPU results.

Recreate the plots with `MPLCONFIGDIR=/tmp/matplotlib python3 plot.py`.
Every plot uses number of sources on the x-axis.

## Accuracy and verification

`erfc_accuracy.txt` compares one million nonnegative inputs per precision against
long-double `std::erfc`, over [0,11] for float and [0,28] for double. It records
maximum absolute error, relative error for normal reference outputs, and relative
error in the benchmark's [0,2.1] screened-radius range. Special values include zero,
interval boundaries, infinity, and NaN. The approximation uses Cody's rational
Chebyshev coefficients from https://netlib.org/specfun/erf and Highway's Exp.

The headerless `verify_rank*.csv` columns are:
`representation,rank,derivative,precision,simd_vs_scalar,scalar_vs_long_double,simd_vs_long_double,max_pair_relative_simd_vs_scalar`.
The first three errors are maximum absolute error divided by maximum absolute
reference component across the case. The last column normalizes within each pair.
These checks cover all ranks 0–5, potential/gradient/Hessian, both precisions, both
source signs and both applicable result signs, and every active count from 0 to 37.
Inputs/outputs are unaligned and component-padded, with sentinel checks on inactive
storage. Separate checks expand identical tesseral moments into Cartesian and
symmetric representations and compare the vector results. Cartesian reference
checks also use nonsymmetric sources to exercise permutation sums.

`verify_highway_scalar_rank2.csv` repeats the same checks with Highway forced to
its scalar target. `verify_sanitized_rank3.csv` repeats rank 3 under ASan/UBSan.
Standalone full-vector erfc disassembly contains packed floating-point arithmetic
and no call instructions or unresolved libm symbols. Existing CPU tests and the
public API example pass; an installed CMake consumer links `libewald::simd` and
checks the spatial derivative provider concepts. No regression tests were added.

## Results

At 4,096 sources, batch size 32, rank 5, potential evaluation. Ratios above one are faster.

| Representation | Double, 1T | Float, 1T | Double, 4T | Float, 4T |
|---|---:|---:|---:|---:|
| cartesian | 0.81× | 0.84× | 0.82× | 0.86× |
| symmetric | 1.68× | 1.90× | 1.60× | 1.70× |
| tesseral | 1.10× | 2.16× | 1.19× | 1.96× |

These are full-traversal speedups over scalar evaluation. The packed-pair speedups from the one-thread run are:

| Representation | Double | Float |
|---|---:|---:|
| cartesian | 3.74× | 8.79× |
| symmetric | 4.85× | 9.47× |
| tesseral | 1.08× | 2.68× |

Cartesian rank 5 is faster in packed arithmetic but slower in full traversal.
The scalar-batch control also slows substantially, indicating that batching
overhead dominates the arithmetic savings for the larger source tensors.
The precise breakdown within gathering, indexing, and storage has not been profiled.

Coulomb improvement over the previous SIMD kernel at the same source count and batch size:

| Precision | Threads | Traversal | Packed pairs (serial) |
|---|---:|---:|---:|
| double | 1 | 1.36× | 1.75× |
| float | 1 | 1.37× | 2.57× |
| double | 4 | 1.38× | 1.74× |
| float | 4 | 1.34× | 2.54× |

The maximum normalized SIMD/scalar discrepancy across the multipole timing cases
was 4.24e-7 for float and 6.04e-16 for double. The separate pair checks
(potential, gradient, Hessian) reached 1.50e-6 and 1.11e-14 pair-relative error.

Plots: [one-thread traversal](multipoles_traversal_1_threads.png),
[four-thread traversal](multipoles_traversal_4_threads.png),
[packed pairs](multipoles_packed_pairs_1_threads.png), [Coulomb before/after](coulomb.png).
