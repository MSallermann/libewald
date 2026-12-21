Installing and linking libewald
===============================

Choose the interface your application will call. Python uses compiled C++ code
through the C interface; it does not implement a separate numerical method.
C++ applications can also define their own kernel types.

These instructions build from a source checkout. Run the build commands from
its root directory. They do not assume that a prebuilt package is published.

Dependencies
------------

The default CPU build requires:

* A C++20 compiler and CMake 3.18 or newer.
* An OpenMP implementation supported by that compiler.
* FFTW 3 development files for both single and double precision, including
  both OpenMP libraries (``libfftw3_omp`` and ``libfftw3f_omp``), and
  ``pkg-config`` to locate them. Builds with ``LIBEWALD_ENABLE_OPENMP=OFF``
  use the pthreads variants (``libfftw3_threads`` and ``libfftw3f_threads``).

Install these dependencies using your system or environment package manager.
CMake reports which dependency it cannot find. If dependencies are installed
in a separate environment, point ``CMAKE_PREFIX_PATH`` at that environment;
``pkg-config`` may also need its ``lib/pkgconfig`` directory in
``PKG_CONFIG_PATH``.

Python additionally requires Python 3.9 or newer. ``pip`` installs the Python
build tools and NumPy from the package metadata, but you must supply the
compiler and native dependencies above.

Python: install and run
-----------------------

.. code-block:: console

   python -m venv .venv
   source .venv/bin/activate
   python -m pip install .
   python examples/prepared_plan.py

The activation command above is for a POSIX shell. The example prints the
potential at two particles in a neutral periodic system. Continue with
:doc:`getting_started` to understand the inputs and switch to PME.

For development, use ``python -m pip install -e '.[test]'`` and run
``python -m pytest``. Reinstall after changing C++ code. A normal installation
is preferable when you only want to use the library.

The Python build compiles the C interface and enabled built-in kernel libraries.
Multipole source ranks through four are enabled by default. Cartesian
multipole extensions are disabled by default; the Python factory defaults to
the packed symmetric representation. CPU extensions default to double
precision and CUDA extensions to single precision. For an application that
only needs charges and dipoles, a smaller build is possible:

.. code-block:: console

   CMAKE_ARGS="-DLIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER=1" python -m pip install .

This limits the available compiled factories; it is not an accuracy setting.
Requesting an unavailable rank or derivative order raises
``NotImplementedError``. See :doc:`python` for the supported kernel factories.
The full Python test matrix additionally enables the Cartesian extension,
CPU float32, and derivative order two with CMake options of the same names.

C++: install a CMake package
----------------------------

Use a separate build directory and an installation directory you can write to:

.. code-block:: console

   cmake -S . -B build/install -DCMAKE_BUILD_TYPE=Release \
     -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.local"
   cmake --build build/install --parallel 2
   cmake --install build/install

In the application's ``CMakeLists.txt``:

.. code-block:: cmake

   cmake_minimum_required(VERSION 3.18)
   project(my_simulation LANGUAGES CXX)
   find_package(libewald CONFIG REQUIRED)
   add_executable(my_simulation main.cpp)
   target_link_libraries(my_simulation PRIVATE libewald::ewald)

Configure the application with
``cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/.local"``.
The imported target supplies the include directories, C++20 requirement, and
configured backend dependencies. Start ``main.cpp`` from
``examples/prepared_plan.cpp``. There is no need to copy libewald headers into
your application or assemble compiler flags manually.

The native C++ install and the Python package are separate installation paths.
The Python wheel does not install the C++ headers and CMake package.

Optional CPU SIMD kernels
-------------------------

Configure libewald with ``-DLIBEWALD_ENABLE_HIGHWAY=ON``. CMake uses an installed
Highway 1.3 or newer when available; set ``CMAKE_PREFIX_PATH`` to select an
installation with its contrib math headers. Otherwise, CMake fetches Highway
1.3.0 with ``FetchContent``, enabling contrib headers and installation while
defaulting Highway's own tests and examples to off. For an offline build, supply
an existing checkout with ``-DFETCHCONTENT_SOURCE_DIR_HWY=/path/to/highway``.
Link applications using the SIMD kernels to ``libewald::simd``. The ordinary
``libewald::ewald`` target does not link Highway.

The current kernels use Highway's static compilation target. Select CPU compiler
flags appropriate for your deployment; ``-march=native`` is useful for local
experiments but targets the build machine. Runtime CPU dispatch is not enabled.
See :doc:`kernels` for the batch interface and available SIMD kernels.

C: enable the compiled interface
--------------------------------

Add ``-DLIBEWALD_BUILD_C_API=ON`` to the native build configuration above.
The core C interface and the selected built-in kernel libraries are installed
together. For the scalar Coulomb example, a downstream CMake project uses:

.. code-block:: cmake

   cmake_minimum_required(VERSION 3.18)
   project(my_simulation LANGUAGES C)
   find_package(libewald CONFIG REQUIRED)
   add_executable(my_simulation main.c)
   target_link_libraries(my_simulation PRIVATE
     libewald::c_api libewald::ewald_kernel_scalar)

Use ``examples/prepared_plan.c`` as ``main.c``. Multipole factories require the
corresponding Cartesian, symmetric, or tesseral extension target; their
boundary contexts also require ``libewald::ewald_kernel_multipole_support``.
See :doc:`c_api` for the library names and ownership rules.

Custom compiled kernel extensions must be rebuilt when the kernel extension
ABI changes. The current ABI identifier is ``EW_ABI_VERSION`` in
``libewald/c/api.h``; it is distinct from the package version.

CUDA and smaller builds
-----------------------

Native C++ CUDA support requires CUDA Toolkit 12 or newer and a compatible host
compiler. Add ``-DLIBEWALD_ENABLE_CUDA=ON`` and set
``CMAKE_CUDA_ARCHITECTURES`` for the GPUs you intend to run on. For example,
``75`` selects the architecture of a GTX 1650 Ti; it is not a universal default.
The installed C++ CUDA target is ``libewald::cuda``.

C and Python CUDA support also requires
``-DLIBEWALD_ENABLE_CUDA_C_API=ON``. This compiles device versions of the
built-in kernels and can take substantially longer. Python accepts these
options through ``CMAKE_ARGS`` just like the rank limit above. A working GPU
driver and device access are needed to run CUDA tests; compiling successfully
does not verify GPU execution. See :doc:`cuda` and the CUDA section of
:doc:`python` for device buffers and streams.

For direct Ewald without the FFTW adapter, configure
``-DLIBEWALD_ENABLE_FFTW=OFF``. Such a CPU build cannot evaluate PME through
FFTW. To disable OpenMP, use ``-DLIBEWALD_ENABLE_OPENMP=OFF``.
Keep tests, benchmarks, and examples off in a production installation unless
you need them; enable ``BUILD_TESTING`` or the corresponding
``LIBEWALD_BUILD_*`` option in a separate development build.
