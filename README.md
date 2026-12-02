# libewald

C++20 library with Python bindings for Ewald summation of long-range,
tensor-valued functions using analytical kernels.

The FFT particle-mesh backend uses FFTW 3. Configure with
`-DLIBEWALD_ENABLE_FFTW=OFF` to build without that adapter.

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

## Development

```sh
python -m pip install -e '.[dev]'
pre-commit install
pre-commit run --all-files
```

The hooks run clang-format and clang-tidy. Reinstall the Python package after
changing C++ code.

## Documentation

```sh
python -m pip install -e '.[docs]'
cmake -S . -B build/docs -DLIBEWALD_BUILD_DOCS=ON -DBUILD_TESTING=OFF
cmake --build build/docs --target docs
```

Open `build/docs/html/index.html` after the build completes.
