Particle-mesh Ewald
===================

Particle-mesh Ewald uses the same ``PreparedPlan`` and field list as direct
Ewald. Its constructor additionally receives ``ParticleMeshParameters``, an
FFT backend, and an interpolation policy. ``DynamicBSplineInterpolation`` lets
the spline order be selected at runtime; the static policy remains available
when the order belongs in the C++ type.

The PME reciprocal path assigns all sources to one mesh, executes one forward
transform, applies each requested reciprocal operator, executes batched inverse
transforms, and gathers the fields. A runtime-sized kernel list therefore
shares assignment and forward-transform work while retaining each field's
compiled contraction.

Choose a grid that resolves the retained reciprocal modes. The helper
``minimum_particle_mesh_grid(cell, reciprocal_cutoff)`` provides a safe lower
bound; a larger grid can reduce interpolation error. Construction validates the
Nyquist condition.

``CufftBackend`` with ``CudaExecutor`` uses the same prepared-plan call and
explicit device buffers. When lattice vectors change, call ``update_cell``,
finish outstanding work, rebuild neighbors, and create a fresh workspace. See
:doc:`workflow` for the common lifecycle and :doc:`mesh_interpolation` for the
interpolation contract.

Native real transforms
----------------------

FFTW and cuFFT support native in-place real-to-complex and complex-to-real
transforms::

    FftwBackend<double> cpu_fft(threads, FftTransform::real);
    CufftBackend<double> gpu_fft(FftTransform::real);

Pass the backend to ``PreparedPlan`` as usual. The default remains
``FftTransform::complex`` for compatibility and comparisons. Float and double,
odd and even grids, batched outputs, cell updates, and reciprocal accumulators
are supported. Both directions remain unnormalized.

Each component uses ``nx * ny * (nz/2 + 1)`` complex storage entries.
In spatial form the same allocation contains real rows padded to
``2 * (nz/2 + 1)`` scalars. Assignment and interpolation access these real
values directly through ``SpatialView``. Reciprocal operators, Fourier
windows, source spectra, and accumulation buffers use the half-spectrum.
There are no packing/unpacking passes or full-complex mirror allocations.
FFTW needs no caller scratch; cuFFT reports its vendor work-area requirement
and uses the caller's stream without added synchronization.

For 55 double-precision grids at 40^3, each grid allocation drops from
53.7 MiB to 28.2 MiB. This Fourier compression is independent of packed
symmetric tensor components.

``source_spectrum()`` reports the layout in ``MeshSpectrum::transform``;
``coefficients`` exposes only stored entries. Its ``real(i)`` and
``imaginary(i)`` accessors accept full-grid logical indices and reconstruct
omitted conjugates without allocating. ``PreparedReciprocalStrain`` accepts
either layout (including mixed source/target layouts). Pass
``FftTransform::real`` as its last constructor argument to prepare only the
half-spectrum and weight interior last-axis modes twice; zero and Nyquist
planes retain weight one.

Real transforms require real spatial fields and Hermitian reciprocal
operators. Custom kernels that do not obey this symmetry must use the complex
backend. Low-level C2R inputs must also satisfy Hermitian symmetry on the
boundary planes; arbitrary non-Hermitian spectra are not supported. PME's
grid/cutoff validation excludes active Nyquist modes, including for derivative
fields, and applies equally to complex and real transforms.

See the
`FFTW real-data layout <https://www.fftw.org/fftw3_doc/Real_002ddata-DFT-Array-Format.html>`_
and `cuFFT data layout <https://docs.nvidia.com/cuda/cufft/index.html#data-layout>`_.
Use ``benchmark_real_fft`` for warmed transform measurements; complete
application speedups still need warmed force-evaluation measurements.
