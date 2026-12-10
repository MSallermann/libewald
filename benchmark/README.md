# CPU/GPU comparison

`benchmark_backends` compares prepared direct Ewald and PME evaluations of
1024 unit dipoles in double precision. It runs OpenMP with 1, 2, 3 and 4
threads, then CUDA device 0, on the same positions and sources. FFTW uses the
same thread count as the OpenMP executor. The executable verifies the actual
OpenMP team size before timing.

```sh
cmake -S . -B build/cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DLIBEWALD_ENABLE_CUDA=ON \
  -DLIBEWALD_ENABLE_OPENMP=ON \
  -DLIBEWALD_ENABLE_FFTW=ON \
  -DLIBEWALD_BUILD_BENCHMARKS=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/cuda --target benchmark_backends --parallel
OMP_PROC_BIND=false build/cuda/benchmark_backends
```

Select the toolkit, supported host compiler, and architecture for your machine.
The defaults are nine timed evaluations after two warmups. `--help` lists the
options for repeat counts and CSV destination. Run from the repository root;
the default output is `benchmark/results/backends.csv`.

Generate a PNG from the saved CSV without rerunning the benchmark:

```sh
python benchmark/plot_backends.py benchmark/results/backends.csv
```

This writes `benchmark/results/backends.png`. Bars show medians and orange
diamonds show minima; the two methods use separate linear time axes.
Install plotting dependencies with `python -m pip install -e '.[benchmark]'`.

The cubic cell has side approximately 19.049, retaining the earlier benchmark's
density of 32 particles per volume 6³. Positions have a minimum periodic
separation of 0.4; randomly oriented dipoles have unit magnitude. Both methods
use alpha 0.7, real cutoff 5, reciprocal cutoff 5, conducting boundary conditions,
and a Verlet list with skin 0.5. PME uses a 64³ grid and B-spline order 6.
These are fixed comparison settings, not parameters optimized for each backend.

Timing measures a complete field evaluation and waits for executor completion.
Plans, buffers, FFT scratch, neighbor lists, and CPU/GPU transfers are outside
the timed region. The same list is reused for every evaluation of a static
configuration. The benchmark therefore measures steady-state evaluation, not
the total cost of a simulation step. CUDA uses the same double precision as CPU.

Console output gives median/minimum times and relative field error. CSV also
records parameters, GPU model, maximum component error, and speedup relative
to the **one-thread OpenMP case of the same method**. The error is
`||field - direct_omp1||₂ / ||direct_omp1||₂` over all particle components.
The reference uses the same cutoffs, so this measures PME approximation and
backend arithmetic differences, not the truncation error of the Ewald sum.
CUDA thread columns contain zero: GPU launch sizes are selected by the executor.

## GPU PME stage timings

Use the same system and numerical settings to profile only CUDA PME:

```sh
build/cuda/benchmark_backends --gpu-stages --warmups 20 --repeats 101
python benchmark/plot_backends.py benchmark/results/gpu_stages.csv
```

This produces `gpu_stages.csv` and `gpu_stages.png` under `benchmark/results`.
The stages are mesh clearing, particle spreading, forward FFT, reciprocal
operators, inverse FFT, gathering, real space, and self/zero-mode corrections.
CUDA events are recorded on the executor stream, with one synchronization at
the end of each evaluation. There is no host synchronization between stages.
The timings measure stream elapsed time, which can include gaps in host launch
submission; event recording itself also adds some overhead.

The CSV includes means, medians, minima and each stage's fraction of the mean
GPU total. The plot uses means so the stage shares add to 100%. A separate
uninstrumented `evaluate_into` wall time provides a check on profiling overhead;
the profiled field must also agree with that normal evaluation. No transfers,
neighbor-list rebuilding or preparation are timed. The profiling sequence uses
internal tasks in the benchmark; it adds no library API.
