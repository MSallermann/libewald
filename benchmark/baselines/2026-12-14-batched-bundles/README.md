# Batched spatial derivative bundles

The optional Highway multipole kernels now evaluate a bundle jointly across
particle pairs. Radial derivatives, coordinate powers and weighted source
components are prepared once per vector block. Each derivative order is
contracted and written before evaluating the next order. Scalar tails share
preparation too. No SIMD value enters a public tensor or view.

The general opt-in is `BatchedRealSpaceDerivativesKernel<Kernel, MaxOrder>`;
see `docs/kernels.rst` for the callback and scalar-span contract. The bundle
exposes `BatchedRealSpaceKernel` automatically when this capability is present.

## Verification

The rebuilt existing CPU suite and public API example both pass.

The standalone verification program checks 108 configurations: multipole ranks
0, 2 and 5, Cartesian/symmetric/tesseral representations, float/double, base
field orders 0 and 1, and maximum additional derivative orders 0, 1 and 2.
Each checks every active pair count from 0 through 37, padded and unaligned
storage, untouched inactive entries, both source conventions and applicable
result conventions. References use scalar bundles in the same precision and
long double. Nonsymmetric Cartesian sources are included.

Maximum normalized SIMD/scalar discrepancy: 3.567e-7 float, 1.855e-15 double.
CSV columns are representation, multipole rank, base field order, maximum
additional derivative order, precision, SIMD/scalar error, scalar/long-double
error, SIMD/long-double error, maximum per-pair relative error. The first three
error columns normalize by the maximum reference magnitude across cases.

Rank 0 also passes AddressSanitizer and UndefinedBehaviorSanitizer. An ordinary
CUDA symmetric rank-1 bundle through second derivatives compiles with NVCC 12.4
and host/device call diagnostics treated as errors. This is a compilation check,
not a GPU execution or Highway-on-CUDA check.

The traversal smoke benchmark checks rank-5 potential/gradient/Hessian bundles
at 1024 sources, batch size 32 and one host thread in all three representations
and both precisions. It also checks packed-pair evaluation. All results agree
with the scalar bundle within the harness tolerances. The CSV retains timings,
but compilation was running concurrently: **these are correctness smoke runs,
not controlled performance measurements**. The previous vector-erfc baseline
is preserved separately and predates joint bundle batching.

## Reproduction

Run from the repository root, using the same installed Highway 1.3.0 described
in the vector-erfc baseline. Replace the installation prefix if needed.

```sh
g++-13 -std=c++20 -O1 -march=native -DVERIFY_RANK=5 \
  -Iinclude -I/tmp/libewald-highway-install/include \
  benchmark/baselines/2026-12-14-batched-bundles/verify-batched-bundles.cpp \
  -L/tmp/libewald-highway-install/lib -lhwy -o /tmp/verify-bundles
/tmp/verify-bundles

g++-13 -std=c++20 -O3 -DNDEBUG -ffp-contract=off -march=native -fopenmp \
  -I. -Iinclude -I/tmp/libewald-highway-install/include \
  benchmark/baselines/2026-12-14-batched-bundles/benchmark-batched-bundles.cpp \
  -L/tmp/libewald-highway-install/lib -lhwy -o /tmp/benchmark-bundles
OMP_PROC_BIND=true OMP_PLACES=cores /tmp/benchmark-bundles
```

Repeat verification with `VERIFY_RANK=0` and `2`; for the sanitizer run use
rank 0, add `-g1 -fsanitize=address,undefined`, and set
`ASAN_OPTIONS=detect_leaks=0` (the execution environment prevents leak scanning).
These are archived verification programs, not additions to the regression suite.
