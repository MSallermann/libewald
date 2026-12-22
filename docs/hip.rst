HIP backend
===============

HIP uses the same prepared C++ evaluator and numerical kernels as CUDA and the
CPU. Select ``HipExecutor``, ``HipBuffer<T>`` / ``HipHostBuffer<T>``, and
``HipfftBackend<Real>``. The CUDA public API remains unchanged.

Build on AMD/ROCm
---------------------

Use a C++20-capable ROCm toolchain with HIP, hipFFT and hipCUB installed, and
CMake 3.21 or newer. Point CMake at the ROCm prefix supplied by your cluster's
module environment. For example, on an MI250 (``gfx90a``):

.. code-block:: sh

   cmake -S . -B build-hip \
     -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_PREFIX_PATH=/opt/rocm \
     -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
     -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
     -DCMAKE_HIP_ARCHITECTURES=gfx90a \
     -DLIBEWALD_ENABLE_HIP=ON \
     -DLIBEWALD_ENABLE_CUDA=OFF
   cmake --build build-hip -j
   ctest --test-dir build-hip -R libewald_hip --output-on-failure

Change the paths and architecture to match the installed modules and GPU.
``LIBEWALD_ENABLE_FFTW=ON`` enables additional GPU-versus-CPU PME regressions;
it is not required for HIP PME itself. No HIP libraries are downloaded during
configuration. Applications link ``libewald::hip`` and compile device-calling
translation units as CMake's ``HIP`` language, including after installation:

.. code-block:: cmake

   project(application LANGUAGES CXX HIP)
   find_package(libewald CONFIG REQUIRED)
   add_executable(application main.hip)
   target_link_libraries(application PRIVATE libewald::hip)

Execution and FFTs
----------------------

.. code-block:: cpp

   #include <libewald/execution/hip.hpp>
   #include <libewald/backends/hipfft.hpp>
   #include <libewald/ewald/evaluation.hpp>

   libewald::HipExecutor executor(0); // Or borrow a hipStream_t on device 0.
   libewald::HipfftBackend<double> fft(libewald::FftTransform::real);
   libewald::HipBuffer<double> positions(3 * molecule_count, executor);
   libewald::HipHostBuffer<double> staging(3 * molecule_count);
   // Fill staging, then enqueue an upload. Keep staging alive until completion.
   positions.upload_async({staging.data(), staging.size()}, executor);
   executor.synchronize();

Pass the executor and FFT backend to ``PreparedPlan`` exactly as in the
:doc:`CUDA workflow <cuda>`. Direct Ewald, real and complex PME transforms,
spectral and mesh-weight differentiation, derivative bundles, custom kernels,
and the neighbor-list algorithms use the common evaluator. The C and Python
interfaces are unchanged; this backend is exposed through the C++ API.

Streams are borrowed, not owned. Operations select their device and restore the
caller's current device. Uploads and downloads require pinned host storage;
their buffers must outlive queued work. Each concurrent evaluation requires
separate workspace/output storage. FFT execution uses workspace-owned scratch
and does not allocate a new work area per transform.

Shared implementation and lane widths
-----------------------------------------

CUDA and HIP share executor kernels, buffer ownership, collective orchestration,
and FFT layout/plan management. Only runtime calls, CUB/hipCUB entry points and
cuFFT/hipFFT entry points differ. These adapters are compile-time policies, not
virtual calls inside numerical loops.

HIP queries the device's native warp/wave width. Reductions and cooperative
real-space/gather tasks specialize for 32 or 64 lanes, including devices with
64-lane waves such as MI250. Small-result gathers retain their per-particle
path. Oversized callback captures use stream-ordered indirect storage instead
of exceeding the backend's kernel-argument budget.

Performance validation
--------------------------

Sharing algorithms avoids an intentionally slower HIP fallback, but does not
guarantee equal timings across different GPUs or FFT libraries. HIP-on-NVIDIA
can check adapter overhead against CUDA on the same device; it does not validate
AMD wave64 execution or rocFFT performance. Run the HIP tests and representative
warm PME measurements on the target AMD system before making that comparison.
