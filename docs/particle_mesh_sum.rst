Particle-mesh Ewald
=======================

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

Differentiation of mesh weights
-----------------------------------

The default ``MeshDifferentiation::spectral`` evaluates derivatives with powers
of ``i*k``. Select differentiated assignment/interpolation weights explicitly::

    ParticleMeshParameters<double> parameters{{40, 40, 40}, {real_cutoff, cutoff}};
    parameters.differentiation = MeshDifferentiation::mesh_weights;

The physical source and result views do not change. The FFT batches instead
contain the intermediate channels of the kernel's mesh decomposition. Packed
multipole derivative bundles use a scalar potential channel; a matrix-valued
kernel can retain several intermediate channels. Real-space, analytic self,
and zero-mode stages are unchanged. Both FFTW and cuFFT support this mode,
including native real transforms, additive outputs, reciprocal accumulation,
and cell updates.

The interpolation must provide differentiated weights. The supplied B-spline
policies do so, including runtime order selection. For continuous derivatives
through order ``d``, select spline order at least ``d+2``. For example, potential
derivatives through fifth order require order seven or eight. Source and target
orders are checked separately; their sum is not the required spline degree.

This changes the finite-mesh approximation. Compare errors at the requested
accuracy, not only at equal grids: the mode is not numerically interchangeable
with spectral differentiation. For an energy-derived interaction, consistent
adjoint source and target maps make the gathered force a derivative of the
discrete mesh energy. Arbitrary unrelated kernel maps do not imply that property.

Custom kernel decomposition
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A kernel explicitly opts in with ``using mesh_decomposition_kernel = MyKernel``
and a ``mesh_decomposition()`` member returning
``MeshDecomposition{source_map, core, result_map}``. The maps describe

.. math::

   K(k) = D_{\mathrm{out}}(ik)\,G(k)\,D_{\mathrm{in}}(ik).

``DifferentialMap<Real, Inputs, Outputs, MaxOrder, MaxTerms>`` stores sparse
terms added with ``add(input, output, {dx, dy, dz}, coefficient)``. Derivatives
are Cartesian; the evaluator applies the cell/grid chain rule, including skew
cells. Source assignment supplies integration-by-parts parity centrally.
Physical signs, multiplicities and basis conversions belong in the maps.

The core supplies ``coordinate_type``, ``source_type``, ``result_type``, and
``prepare_reciprocal_space(k)`` with the usual prepared complex-map ``apply``.
It need not implement pair, self, or boundary operations. Its source/result
component counts must match the intervening map dimensions. There is no
scalar-potential or multipole restriction on this contract. On CUDA, its
prepared map must be device-callable and uploadable, just like ordinary
reciprocal maps.

``SpatialDerivativeBundle`` composes its extra derivatives with the base
result map. For ordinary tensor outputs without a decomposition, it can use
the entire base reciprocal kernel as its core and differentiate only the
additional requested derivatives. Fully symmetric packed outputs require an
explicit decomposition to establish the common derivative structure.

``MeshSpectrum::differentiation`` identifies the representation of retained
source spectra. Weight-differentiated spectra contain contracted channels,
not raw moment components. They also borrow a source-map signature from the
plan, so reuse rejects incompatible differential maps even when both produce
one scalar channel. Existing spectral strain contractions reject these
spectra: a consistent strain calculation must also differentiate the
cell-dependent assignment and result maps.

Native real transforms
--------------------------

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
