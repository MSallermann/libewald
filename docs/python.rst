Python prepared evaluation
==========================

Python uses a thin pybind11 wrapper over :doc:`c_api`. Kernel dispatch,
prepared data, neighbor lists and numerical workspaces live in the C library.
There is one ``PreparedPlan`` for both direct and particle-mesh Ewald.

The smallest complete program is ``examples/prepared_plan.py``:

.. code-block:: python

   import numpy as np
   import libewald as ew

   cell = np.eye(3) * 6.0
   positions = np.array([[1.0, 1.0, 1.0], [3.0, 2.0, 2.0]])
   charges = np.array([1.0, -1.0])
   executor = ew.Executor(threads=2)
   plan = ew.PreparedPlan(
       cell, [ew.CoulombPotentialKernel(0.8)], 4.0, 5.0, executor
   )
   workspace = plan.make_workspace(executor)
   potential = np.empty(2)
   plan.evaluate_into(positions, charges, [potential], workspace, executor)

The Python binding borrows these arrays for the call and synchronizes the
selected executor before returning. ``contexts`` can be omitted for kernels
with an empty zero-mode context, such as the Coulomb potential.

Fields and spatial derivatives
------------------------------

.. code-block:: python

   import numpy as np
   import libewald as ew

   cell = np.eye(3) * 8.0  # Lattice vectors are columns.
   positions = np.array([[0.2, 0.3, 0.4], [1.2, 1.3, 1.4]])
   dipoles = np.array([[1.0, 0.2, -0.4], [-0.3, 0.8, 0.5]])
   executor = ew.Executor(threads=4)
   kernels = [ew.MultipoleKernel(0.8, 1, 1), ew.MultipoleKernel(0.8, 1, 2)]
   plan = ew.PreparedPlan(cell, kernels, 6.0, 8.0, executor)
   workspace = plan.make_workspace(executor)
   field = np.empty((2, 3))
   gradient = np.empty((2, 3, 3))
   context = ew.MultipoleZeroModeContext(dipoles.sum(axis=0), np.linalg.det(cell))
   plan.evaluate_into(positions, dipoles, [field, gradient], workspace, executor,
                      contexts=[context, context])

Here ``field`` stores the potential gradient and ``gradient`` its Hessian.
Negate these arrays to obtain the electric field and its gradient.

Outputs and contexts follow kernel order. A list has one source shape,
precision and backend, but can contain different kernel types and result
shapes. ``kernel.source_shape`` and ``kernel.result_shape`` exclude the particle
axis; ``plan.result_shapes`` lists all requested result shapes. The spatial
derivative axis follows the field axes.

To use PME, supply ``grid=(32, 32, 32), spline_order=6, fft_threads=4`` to the
same constructor. Orders 1–8 are supported; order 2 is trilinear. Direct plans
share structure factors; PME plans share source assignment and the forward
FFT, and batch the inverse transforms across requested outputs.
Use ``transform=ew.FftTransform.real`` for padded real FFTs with a stored
half-spectrum, and ``differentiation=ew.MeshDifferentiation.mesh_weights`` to
evaluate derivatives through assignment/interpolation weights. The defaults are
``FftTransform.complex`` and ``MeshDifferentiation.spectral``. Mesh-weight
plans require kernels with a mesh decomposition and matching source differential
maps. ``PreparedReciprocalStrain`` also accepts ``transform``; its input plans
use spectral differentiation.
``minimum_particle_mesh_grid(cell, reciprocal_cutoff)`` returns the minimum
odd grid extents covering the reciprocal cutoff.

Built-in kernels
----------------

Read :doc:`multipoles` before choosing a multipole representation. It defines
what the components mean, how Cartesian and tesseral bases differ, and when
converting between them removes trace information.

* ``CoulombPotentialKernel(alpha)``: scalar sources and scalar potential;
  requires neutrality and fixes the average potential to zero.
* ``YukawaChargeKernel(alpha, kappa)``: scalar screened potential. Supply
  ``YukawaZeroModeContext(total_charge, volume)``.
* ``MultipoleKernel(alpha, multipole_order=1, derivative_order=0,
  representation="symmetric")``: select the full Cartesian, packed symmetric,
  or real tesseral representation. Cartesian sources have shape
  ``(3,) * multipole_order``; packed symmetric sources have
  ``binomial(l + 2, 2)`` components; tesseral sources have ``2*l + 1``
  components. The built-in Python factories support source orders from zero
  through the configured maximum (4 by default; set
  ``LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER`` in CMake). The maximum spatial
  derivative order is controlled independently with
  ``LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER`` in CMake (1 by default).
  Cartesian kernels return full arrays with shape
  ``(3,) * derivative_order``. Symmetric and tesseral kernels return
  packed symmetric Cartesian results with ``binomial(derivative_order + 2, 2)``
  components for positive orders. Order zero is a scalar potential; orders
  one and two return its gradient (3 components) and Hessian (6 components)
  when those derivative orders are compiled.
  The electric field is minus the potential gradient. Tesseral describes the source representation, not the
  result representation. Query ``kernel.result_shape`` when allocating outputs.
  Supply ``MultipoleZeroModeContext`` for
  multipole fields; its total dipole is ``charges @ positions`` for charge
  sources and ``dipoles.sum(axis=0)`` for dipoles.

All factories accept ``dtype=np.float32`` or ``np.float64`` and
``backend="openmp"`` or ``"cuda"``. If omitted, dtype defaults to float64 for
OpenMP and float32 for CUDA. Context precision must match the kernel.
Multipoles accept ``convention="physical_potential"`` (default) or
``"raw_derivative"`` for the source sign. Independently, set
``result_convention="electric_field"`` to return E at derivative order 1,
its gradient at order 2, and so on. Order 0 is rejected with this option.
The default ``result_convention="potential_derivative"`` returns derivatives
of phi. Both conventions are runtime options and are inherited by derivative
bundles; no Python sign-conversion loop is needed. For example:

.. code-block:: python

   field = libewald.MultipoleKernel(
       0.8, 2, 1, representation="symmetric", result_convention="electric_field")

Every factory accepts ``strain=True`` to append two
cell-deformation axes to its result; see :doc:`strain`. Include the ordinary
kernel and its strain variant in one list to share Fourier work.

Call ``kernel.spatial_derivative_bundle(order=1)`` on a kernel that provides
spatial derivatives. The requested order must have been compiled into the
kernel; unsupported orders raise ``NotImplementedError``. The result contains
the field and symmetric Cartesian derivatives through that order. For Cartesian
kernels, use ``spatial_derivative_channel`` when indexing the final derivative
axis. Symmetric and tesseral kernels instead return a single packed axis of
fully symmetric field tensors, grouped by rank. With base field rank ``r``
(``derivative_order``), include the field indices in the x/y/z counts and
use ``spatial_derivative_channel(r + order, counts) -
spatial_derivative_channel_count(r - 1)`` as the flat component index for
``r > 0``; for ``r == 0`` the subtraction is zero.
Always allocate from the returned kernel's result shape. See :doc:`kernels`
for the component ordering and strain layout.

Buffers, stages and reuse
-------------------------

Positions, sources and outputs accept the CPU buffer protocol, including
NumPy arrays, memoryviews and ``array.array``. Numerical storage is borrowed:
there is no dtype conversion, input copy, implicit output allocation, or
transfer between devices. Native-endian float32/float64 data and strided,
including negative-stride, views are supported. Outputs must be writable and
must not overlap inputs or each other. Ordinary transposed and sliced outputs
are accepted; layouts whose distinct component addresses cannot be established
by the stride check are rejected.

``evaluate_into`` accepts ``stage=Stage.real_space``, ``reciprocal_space``,
``self_correction``, or ``zero_mode``; the default is ``complete``. The self
contribution already has its subtractive sign. Use ``write=WriteMode.add``
to accumulate a contribution into existing outputs. Contexts are needed only
for complete or zero-mode evaluation; use ``None`` for kernels with empty
contexts, such as the Coulomb potential.

Plans, native workspaces and output arrays can be reused. Python buffer
metadata is constructed per call, so the Python wrapper does not promise
zero allocations. The native evaluation reuses its prepared scratch.
Independent workspaces permit concurrent evaluations; the GIL is released
during evaluation. Do not update a plan, context or neighbor list during an
outstanding evaluation, reuse a workspace concurrently, or mutate borrowed
buffers while they are being read or written.

After changing the cell:

.. code-block:: python

   plan.update_cell(new_cell, executor, workspace=workspace)
   context.update(dipoles.sum(axis=0), np.linalg.det(new_cell))

The selected workspace retains its FFT buffers; other workspaces and retained
spectra become stale. Omitting ``workspace`` invalidates every old workspace.
Update boundary data and rebuild neighbor lists
as appropriate. Kernel parameters, cutoffs and the ordered field list remain
fixed; changing those requires preparing another plan.

Neighbor lists
--------------

``neighbors=None`` enumerates all particle pairs. For repeated evaluation:

.. code-block:: python

   neighbors = ew.VerletNeighborList(dtype=np.float64)
   neighbors.rebuild(cell, positions, cutoff=6.0, skin=0.5, executor=executor)
   if neighbors.needs_rebuild(cell, positions, cutoff=6.0, executor=executor):
       neighbors.rebuild(cell, positions, cutoff=6.0, skin=0.5, executor=executor)
   plan.evaluate_into(positions, dipoles, [field, gradient], workspace, executor,
                      contexts=[context, context], neighbors=neighbors)

Rebuilding is explicit and uses the selected executor. Alternatively pass
``neighbors=(offsets, images, translations)``. ``offsets`` is a contiguous
native ``np.uintp`` row-offset array, ``images`` has shape ``(M, 2)`` and contains
``(source, translation_index)`` pairs, and ``translations`` has shape ``(T, 3)``
in the plan precision, stored as contiguous packed xyz rows. Use
``np.ascontiguousarray(translations)`` for sliced, reversed, or Fortran-layout
tables. The translation table should cover ``cutoff + skin``.
CPU offsets and image bounds are checked; device rows are not downloaded or
scanned.

CUDA
----

Build the Python package with
``CMAKE_ARGS="-DLIBEWALD_ENABLE_CUDA=ON -DLIBEWALD_ENABLE_CUDA_C_API=ON"``
when Python CUDA evaluation is required. The second option compiles the
CUDA implementations for the optional built-in C/Python kernel extensions and
is separate because it adds a substantial compile-time cost.
Select ``backend="cuda"`` on kernels and the neighbor-list owner, and use
``Executor("cuda", device=0, stream=stream.ptr)``. CUDA arrays must expose
``__cuda_array_interface__`` and either ``__dlpack_device__`` or ``device.id``;
CuPy supports both. Numerical arrays and custom neighbor rows stay on the device.
Contexts and cell matrices stay on the host.

The producer stream declared by each array must match the executor stream.
With CuPy, allocate/upload and call ``evaluate_into`` inside ``with stream:``.
The stream is borrowed: retain its Python owner while the executor is in use.
Python evaluation synchronizes that stream before returning, including when a
partially submitted calculation fails. C and C++ retain their asynchronous
interfaces. No CUDA-specific numerical code is implemented in the binding.

Custom compiled kernels
-----------------------

Use the C factory described in :doc:`c_api`. Transfer its returned reference
with ``Kernel.from_address(address, owner=module)`` and its context with
``Context.from_address(address, owner=module)``. ``module`` is the Python owner
of the loaded factory library, for example a ``ctypes.CDLL``. These methods
**take ownership**: do not destroy the transferred handles yourself. All
handles must come from the same C ABI/library instance as the binding.

Plans and workspaces retain kernel owners, keeping factory modules loaded until
their destruction callbacks finish. A Python callable cannot substitute
for a compiled numerical kernel. See ``examples/custom_kernel_c.cpp`` for a
factory and ``tests/python/test_prepared.py`` for loading it from Python.

Complete example
----------------

Run ``python examples/dipole_observables.py``. The equivalent C and C++ programs
are ``examples/dipole_observables.c`` and ``examples/dipole_observables.cpp``.
They compute charge–charge, charge–dipole and dipole–dipole energies,
translational forces, torques, dipole source gradients and periodic virials.
The examples check energy derivatives by finite differences, both conducting
and vacuum boundaries, and PME against direct Ewald.

Global reciprocal strain without particle strain fields
-------------------------------------------------------

``PreparedReciprocalStrain`` contracts the reciprocal strain operator directly
with source and target Fourier coefficients. It avoids inverse FFTs and particle
interpolation for strain. Ordinary field and force transforms are unchanged.
Packed symmetric/tesseral results, polynomial derivative evaluation, and
separable reciprocal operators are provided by the same compiled kernels used
by C++ callers.

For example, for a scalar Coulomb energy:

.. code-block:: python

   executor = ew.Executor(threads=1)
   kernel = ew.CoulombPotentialKernel(alpha)
   mesh = dict(grid=(24, 24, 24), spline_order=8)
   plan = ew.PreparedPlan(cell, [kernel], real_cutoff, reciprocal_cutoff,
                          executor, **mesh)
   work = plan.make_workspace(executor)
   reduction = ew.PreparedReciprocalStrain(
       cell, kernel, reciprocal_cutoff, executor, **mesh)
   scratch = reduction.make_workspace(executor)
   potential = np.empty_like(charges)
   strain = np.empty((3, 3), dtype=charges.dtype)

   plan.evaluate_into(positions, charges, [potential], work, executor,
                      stage=ew.Stage.reciprocal_space)
   reduction.evaluate_into(plan, work, plan, work, strain, scratch, executor)
   reciprocal_virial = -0.5 * strain.T

The returned component ``strain[a,b]`` is the target-weighted sum of the
reciprocal field derivative with respect to ``epsilon[a,b]`` at fixed fractional
positions and fixed Cartesian source/target components. No energy prefactor,
minus sign, or transpose is built in. The example uses
``U = 0.5 * sum(charges * potential)`` and
``W[i,j] = -dU/d(epsilon[j,i])``. Multipole energy conventions can require
different prefactors. Add real-space, self, boundary and any application-specific
source/target deformation contributions separately.

For distinct targets, create a compatible target plan and separate workspace,
then call ``target_plan.assign_source_spectrum(positions, targets, target_work,
executor)``. This performs assignment and a forward FFT only. Its source shape
must match the field kernel's result shape. In particular, tesseral sources still
need Cartesian target coefficients. Pass both plans/workspaces to
``evaluate_into``. Source spectra retained by an ordinary reciprocal evaluation
need no additional forward transform. Assignment replaces the spectrum in that
workspace; use separate workspaces when both spectra must coexist.

Optional ``weights=...`` is a host NumPy tensor with the kernel's result shape,
without a particle axis. It is copied during preparation, including for CUDA.
Use it for target-component multiplicities and coupling prefactors exactly once;
the kernel already accounts for source multiplicities. Omission means unit
weights. Source and target plans must use the reduction's cell, grid, precision,
backend and spline order. Recreate the reduction after changing its cell, kernel,
mesh or reciprocal cutoff. Cell updates invalidate old plan workspaces.

Python synchronizes CUDA calls before returning. Output must be a writable,
contiguous ``(3,3)`` array in executor memory (NumPy on CPU, CUDA Array Interface
on GPU). Independent workspaces may be used concurrently; a workspace must not
be reused while another call is using it. The existing ``strain=True`` kernels
remain available when particle-resolved strain fields are needed.

Kernel capabilities
-------------------

Inspect ``kernel.capabilities`` before preparing a plan. Its
``differentiation_modes`` lists supported strategies;
``minimum_mesh_weight_spline_order`` is zero for kernels without a mesh
decomposition, otherwise it gives the required interpolation order.
``maximum_spline_order`` gives the compiled C API limit. The boolean fields
``spatial_derivative_bundles`` and ``reciprocal_strain`` indicate whether those
optional constructors are available. For example:

.. code-block:: python

   caps = kernel.capabilities
   if MeshDifferentiation.mesh_weights in caps.differentiation_modes:
       spline_order = max(4, caps.minimum_mesh_weight_spline_order)

In C++, ``FieldKernel::minimum_spline_order(strategy)`` returns the required
order, or zero when that strategy is unsupported.
