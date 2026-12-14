# SIMD across reciprocal modes

Optional Highway kernels now return prepared reciprocal maps supporting
`BatchedReciprocalOperator`. Host PreparedPlan uses their cached batches for
PME Fourier-space multiplication and direct reciprocal map application.
The reusable `SimdSeparableReciprocalOperator` also lets other separable kernels
opt in without implementing real-space SIMD.

The batch stores real source factors and complex field factors separately,
transposed across modes. Derivative bundles absorb their Fourier monomials into
field factors once at preparation and keep one source projection per mode.
PME uses FFT storage directly. Direct plans reuse workspace buffers for layout
conversion. Inactive modes are masked, and wholly inactive vectors skip source
loads. All output modes are overwritten, including inactive modes.

## Measurement scope

`modes.csv` was produced with `benchmark_reciprocal_simd`, GCC 13, Release,
`-march=native -ffp-contract=off`, and Highway 1.3.0 on the same host as the
vector-erfc baseline. No compilation or other verification ran during timing.
Seven rotated samples, median time, one thread. Each variant calibrates its
repetition count to at least 5 ms; compiler barriers separate evaluations and
all timed output is consumed afterwards.
Each case checks agreement before timing. Source code is in
`benchmark/benchmark_reciprocal_simd.cpp`.

The benchmark covers rank-5 Cartesian, symmetric and tesseral multipoles,
float/double, potential alone and potential/gradient/Hessian bundles, and
256/4096/32768 modes. Dense layouts have six of every seven modes active;
sparse layouts have the first 16 of each 64-mode block active. These are
synthetic occupancy patterns, not physical mesh-cutoff geometries.

These timings measure **cached Fourier map application only**, including
reading the component-major interleaved complex inputs and writing outputs.
They exclude preparation, FFTs, interpolation, direct structure-factor
reductions and particle projection. Bundle improvements include both SIMD and
moving derivative field expansion into preparation. They are not end-to-end
solver speedups. The standard scalar kernel implementations are the baseline.
`initial-short-samples.csv` retains the preliminary ten-iteration measurements,
superseded by the calibrated runs in `modes.csv`; do not use those short samples
for performance conclusions.

## Results

Speedup over cached scalar maps at 32768 modes (one thread, rank 5):

Dense synthetic occupancy:

| Representation | Potential double | Potential float | Bundle double | Bundle float |
|---|---:|---:|---:|---:|
| cartesian | 5.77× | 9.59× | 5.31× | 10.82× |
| symmetric | 4.44× | 7.47× | 2.02× | 4.09× |
| tesseral | 1.09× | 1.54× | 1.67× | 2.33× |

Sparse synthetic occupancy:

| Representation | Potential double | Potential float | Bundle double | Bundle float |
|---|---:|---:|---:|---:|
| cartesian | 4.93× | 7.21× | 4.61× | 6.64× |
| symmetric | 2.36× | 3.92× | 2.03× | 3.49× |
| tesseral | 0.81× | 1.74× | 1.30× | 2.53× |

The sparse double tesseral potential-only case is slower (0.81×); the SIMD
backend remains explicitly selected by the kernel type. No measured-case
threshold or automatic scalar substitution was introduced.

The first calibrated run exposed outlined TensorFieldView indexing calls in
the SIMD loop. `before-inline-addressing.csv` preserves those measurements.
The final backend computes addresses from signed view strides inside the SIMD
loop. Disassembly of the final double tesseral potential batch specialization
contains no calls; native and sanitizer stride checks pass after the change.

## Verification

- Rank-5 individual gradient kernels and gradient/Hessian/third-derivative
  bundles: all three representations, float/double, counts 0–37, arbitrary
  subranges, interleaved/SoA/AoS/reversed mode strides, padding guards, cutoff
  masks and entirely inactive batches. Inactive inputs contain NaNs and must
  still produce exact zeros. Coordinate-plane wavevectors are included.
- Rank-2 cases pass AddressSanitizer and UndefinedBehaviorSanitizer, including
  wholly inactive blocks. Leak scanning is disabled because of the execution
  environment.
- Rank-0 cases pass Highway's forced scalar target, including wholly inactive
  blocks and the final signed-stride addressing implementation.
- A custom separable map with both nonzero real and imaginary field factors
  passes the same strided checks, independent of multipole formulas.
- Rank-5 direct and FFTW-backed PME plans: individual potentials and bundles
  through second derivatives, all representations and both precisions, two
  host threads, nonorthogonal cells, additive writes, cell updates, and no
  active modes. Maximum normalized differences: 2.690e-7 float, 4.547e-16 double.
- Existing rebuilt CPU test suite and public API example pass.
- NVCC 12.4 compiles the ordinary CUDA bundle field model, instantiating the
  common evaluator with host/device call diagnostics treated as errors.
  This is a compilation check, not a GPU execution benchmark.
- An installed CMake consumer links `libewald::simd`, uses the public separable
  backend, and verifies that a multipole bundle satisfies the batch concept.

Verification sources and CSVs are archived here; no regression tests were added.
Mode-check CSV columns are representation, precision, normalized maximum error.
Plan-check columns are representation, precision, direct/PME, cutoff, error.
The small positive cutoff 0.01 produces no nonzero active modes for these cells.

## Reproduction

Enable `LIBEWALD_ENABLE_HIGHWAY` and `LIBEWALD_BUILD_SIMD_BENCHMARK`, providing
Highway 1.3.0 through `CMAKE_PREFIX_PATH`, as in the vector-erfc baseline.

```sh
cmake --build build/highway-experiment --target benchmark_reciprocal_simd
build/highway-experiment/benchmark_reciprocal_simd > reciprocal.csv
```

An optional argument restricts the mode count to 256, 4096 or 32768.
For standalone mode verification, from the repository root:

```sh
g++-13 -std=c++20 -O1 -march=native -DVERIFY_RANK=5 \
  -Iinclude -I/tmp/libewald-highway-install/include \
  benchmark/baselines/2026-12-14-reciprocal-simd/verify-reciprocal-simd.cpp \
  -L/tmp/libewald-highway-install/lib -lhwy -o /tmp/verify-reciprocal
/tmp/verify-reciprocal
```

For sanitizer coverage use rank 2, add `-g1 -fsanitize=address,undefined`, and
run with `ASAN_OPTIONS=detect_leaks=0`. For the forced scalar target use rank 0
and add `-DHWY_COMPILE_ONLY_SCALAR`. Plan verification additionally needs
`-fopenmp -DLIBEWALD_HAS_FFTW=1`, libewald's FFTW-enabled archive, and the FFTW
float/double libraries and their thread libraries.
