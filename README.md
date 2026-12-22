# libewald

libewald evaluates long-range interactions in three-dimensional periodic cells
using direct Ewald or particle-mesh Ewald (PME). It provides Coulomb, Yukawa,
and multipole kernels, spatial and cell derivatives, and CPU and CUDA execution.
You can use it from C++, C, or Python; C++ also supports custom analytical kernels.

## Start here

1. [Install the library](docs/installation.rst).
2. [Run and understand a first calculation](docs/getting_started.rst).
3. Follow the [C++](docs/workflow.rst), [Python](docs/python.rst), or
   [C](docs/c_api.rst) guide for your application.

Reading the source? Start with the [guide to `include/`](include/README.md):
it gives a header reading order, explains the main objects, and follows an
evaluation from particle fields to numerical tasks.

The library returns fields and derivatives. Your application combines them with
its sources to obtain energies, forces, torques, and virials. The
[observables guide](docs/observables.rst) explains these contractions; the
[strain guide](docs/strain.rst) covers cell derivatives and global reductions.

## Python from a source checkout

You need a C++20 compiler, OpenMP, and FFTW development libraries (single and
double precision, including their threaded variants). See the
[installation guide](docs/installation.rst) for dependencies and build options.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/prepared_plan.py
```

This compiles the bindings and built-in kernels. It does not require you to
build or run the test suite. For development, install with `-e '.[test]'` and
run `python -m pytest`. The default build is intentionally small: it uses the
symmetric representation, CPU double precision, CUDA single precision, and
derivative orders through one. To run the full Python feature matrix, enable
the optional Cartesian and CPU single-precision extensions and derivative
order two while installing:

```sh
CMAKE_ARGS="-DLIBEWALD_BUILD_C_API_CARTESIAN=ON \
  -DLIBEWALD_BUILD_C_API_CPU_FLOAT32=ON \
  -DLIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER=2" \
  python -m pip install -e '.[test]'
python -m pytest
```

## C++ and C installation

From the source checkout:

```sh
cmake -S . -B build/install -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build/install --parallel 2
cmake --install build/install
```

Downstream C++ projects use `find_package(libewald CONFIG REQUIRED)` and link
`libewald::ewald`. Enable `-DLIBEWALD_BUILD_C_API=ON` to install the C interface
and compiled kernel libraries. The [installation guide](docs/installation.rst)
contains complete downstream CMake examples for both interfaces.

Both precisions are supported; see [scalar precision](docs/precision.rst).
The [CUDA guide](docs/cuda.rst) and [HIP guide](docs/hip.rst) describe device execution, and the installation
guide explains the separate native and C/Python CUDA build options.

## Build and test the C++ library

Use a separate development build:

```sh
cmake -S . -B build/dev -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/dev --parallel 2
ctest --test-dir build/dev --output-on-failure
```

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
