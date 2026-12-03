"""Configure the library and bindings, then check their translation units."""

from pathlib import Path
import shutil
import subprocess
import sys

import pybind11


def main():
    root = Path(__file__).resolve().parents[1]
    build = root / "build" / "clang-tidy"
    if shutil.which("clang-tidy") is None:
        sys.exit("clang-tidy is required; install the LLVM tools first.")
    subprocess.run(
        [
            "cmake", "-S", str(root), "-B", str(build),
            "-DCMAKE_BUILD_TYPE=Debug",
            "-DBUILD_TESTING=OFF",
            "-DLIBEWALD_BUILD_PYTHON=ON",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
        ],
        check=True,
    )
    # Clang may not discover standard headers from a Conda/GCC toolchain.
    includes = (build / "compiler-includes.txt").read_text().split(";")
    # Conda's CPython headers configure GCC atomics. Clang supports the same
    # builtins, but its standalone tooling does not inherit that configure test.
    extra_args = ["--extra-arg=-D_Py_USE_GCC_BUILTIN_ATOMICS=1"]
    extra_args.extend(f"--extra-arg=-isystem{path}" for path in includes if path)
    subprocess.run(
        [
            "clang-tidy",
            "-p",
            str(build),
            *extra_args,
            str(root / "src/libewald.cpp"),
            str(root / "src/backends/fftw.cpp"),
            str(root / "bindings/module.cpp"),
        ],
        cwd=root,
        check=True,
    )


if __name__ == "__main__":
    main()
