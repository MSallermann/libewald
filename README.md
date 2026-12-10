# libewald

C++20 library with C and Python interfaces for Ewald summation of long-range,
tensor-valued functions using analytical kernels.

The C and Python interfaces are optional. The default CMake build provides the
C++ template library and its prepared runtime-sized evaluation interface;
enable `-DLIBEWALD_BUILD_C_API=ON` for the C ABI. Python
builds enable this option automatically.

The C++ API supports `float` and `double`; see [scalar precision](docs/precision.rst).
Include `<libewald/core.hpp>` for the dependency-light tensor, execution, and
kernel building blocks, `<libewald/ewald/evaluation.hpp>` for prepared field
evaluation, or `<libewald/ewald.hpp>` for the complete C++ API. Validation-only
field convergence helpers are available from
`<libewald/ewald/convergence.hpp>`.
The CPU particle-mesh backend uses the single- and double-precision FFTW 3
libraries, including their threaded variants. Configure with
`-DLIBEWALD_ENABLE_FFTW=OFF` to build without that adapter.
The optional [CUDA backend](docs/cuda.rst) supports direct and particle-mesh
Ewald evaluation using cuFFT, with explicit device buffers and streams.

Start with `examples/prepared_plan.cpp` and the [prepared evaluation guide](docs/workflow.rst),
then see the [charge-and-dipole examples](examples/). The [kernel capability guide](docs/kernels.rst)
lists the information custom kernels provide and which calculations it enables.
The [C interface](docs/c_api.rst) supports the same prepared workflow and
compiled custom kernels; see [the minimal C example](examples/prepared_plan.c)
and [the custom-kernel C example](examples/prepared_fields.c). The same minimal
workflow is available in [Python](examples/prepared_plan.py).

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Python

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
```

The [Python API](docs/python.rst) calls the C library through a thin pybind11
wrapper. Run `python examples/dipole_observables.py` for mixed charge/dipole
energies, forces, torques, source gradients and virials. Matching
[C](examples/dipole_observables.c) and [C++](examples/dipole_observables.cpp)
examples use the same configuration.

## Validation

```sh
python -m pip install -e '.[validation]'
python validation/validate_particle_mesh.py
```

Writes a convergence plot (PNG) and measurements (CSV) to `validation/results/`.
Use `--help` to select mesh sizes, spline orders, and output paths. The dipole
variant is `python validation/validate_particle_mesh_dipole.py`.

Independent kernel checks also generate PNGs and CSVs in `validation/results/`:

```sh
python validation/validate_coulomb.py     # Coulomb against direct Yukawa sums
python validation/validate_dipole.py      # Dipoles against charge-pair differences
python validation/validate_quadrupole.py  # Quadrupoles against dipole-pair differences
```

Each accepts `--output PATH` to change the output filename prefix.

## Development

```sh
python -m pip install -e '.[dev]'
pre-commit install
pre-commit run --all-files
```

The hook runs clang-format. Reinstall the Python package after changing C++
code.

## Benchmarking

```sh
cmake -S . -B build -DLIBEWALD_BUILD_BENCHMARKS=ON
cmake --build build --target benchmark_particle_mesh --parallel
build/benchmark_particle_mesh
python -m pip install -e '.[benchmark]'
python benchmark/plot_particle_mesh.py benchmark/results/particle_mesh_cpp.csv
```

This compares prepared direct and particle-mesh C++ evaluations across particle
counts, multiples of the per-cell Nyquist-minimum mesh, and spline orders. Plans, workspaces, and output fields are
created before timing starts. The benchmark writes
`benchmark/results/particle_mesh_cpp.csv`; the separate plotting script writes
the matching PNG. The simulation cell scales with particle count to keep the
average particle density fixed. Use `build/benchmark_particle_mesh --help` to
change the sweep, mesh multipliers, thread count, or output path.

For a fixed 1024-particle comparison of OpenMP (1–4 threads) and CUDA,
see the [CPU/GPU benchmark](benchmark/README.md).

## Documentation

```sh
python -m pip install -e '.[docs]'
cmake -S . -B build/docs -DLIBEWALD_BUILD_DOCS=ON -DBUILD_TESTING=OFF
cmake --build build/docs --target docs
```

Open `build/docs/html/index.html` after the build completes.
