# libewald

C++20 library with Python bindings for Ewald summation of long-range,
tensor-valued functions using analytical kernels.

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
