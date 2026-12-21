C interface
===========

Include ``<libewald/c/api.h>`` and link ``libewald::c_api``. The shared library
is ``libewald_c``. A pure C CMake project can link ``libewald::c_api`` without
enabling the C++ language. It uses the same prepared evaluator as C++; there is no
second summation implementation.

The C ABI is disabled by default. Configure
``-DLIBEWALD_BUILD_C_API=ON`` when it is needed. Built-in kernels are separate
optional extension libraries: enable them with
``LIBEWALD_BUILD_C_API_KERNELS`` and select individual extensions with
``LIBEWALD_BUILD_C_API_SCALAR``, ``LIBEWALD_BUILD_C_API_CARTESIAN``,
``LIBEWALD_BUILD_C_API_SYMMETRIC``, and ``LIBEWALD_BUILD_C_API_TESSERAL``.
The core ``libewald_c`` library contains only the generic ABI and prepared
evaluator. The corresponding extension libraries are
``libewald_kernel_scalar``, ``libewald_kernel_cartesian``,
``libewald_kernel_symmetric``, and ``libewald_kernel_tesseral``; the multipole
context support is provided by ``libewald_kernel_multipole_support``.

The smallest executable example is ``examples/prepared_plan.c``. It evaluates a
neutral scalar Coulomb system with one output field and mirrors
``examples/prepared_plan.cpp``. ``examples/prepared_fields.c`` is the complete
custom-kernel example: it evaluates
a custom two-component Yukawa field, its spatial derivative, and its cell
deformation derivative with one ordered kernel list. Its C++ factories live
in ``examples/custom_kernel_c.cpp``.

CUDA support in the C API is optional. Configure both
``-DLIBEWALD_ENABLE_CUDA=ON`` and
``-DLIBEWALD_ENABLE_CUDA_C_API=ON`` to compile the built-in CUDA extension
implementations.
The second option has a substantial compile-time cost. If it is disabled, the
C API remains available for CPU executors and reports ``EW_UNSUPPORTED`` for
CUDA evaluation; the native C++ CUDA backend is unaffected.

Preparation and evaluation
--------------------------

1. Create an explicit executor with ``ew_executor_create``. OpenMP takes a
   thread count (zero selects the runtime default), device ``-1``, and a null
   stream. CUDA takes zero CPU threads, a device ordinal, and a borrowed stream.
2. Create kernels and their host zero-mode contexts. Include
   ``<libewald/c/kernels/scalar.h>`` for the scalar extension and
   ``<libewald/c/kernels/multipole.h>`` for multipole extensions. Link the
   corresponding extension library with ``libewald_c``. These extensions provide
   Coulomb, Yukawa, and the enabled built-in multipole representations through
   the configured maximum source order. The default maximum is 4; set
   ``LIBEWALD_MAX_BUILTIN_MULTIPOLE_ORDER`` in CMake to change it. The default
   maximum spatial derivative order is 1; set
   ``LIBEWALD_MAX_BUILTIN_DERIVATIVE_ORDER`` to compile additional derivative
   orders. By default, CPU extensions compile double precision and CUDA
   extensions compile single precision. Enable the corresponding
   ``LIBEWALD_BUILD_C_API_CPU_FLOAT32``,
   ``LIBEWALD_BUILD_C_API_CPU_FLOAT64``,
   ``LIBEWALD_BUILD_C_API_CUDA_FLOAT32``, or
   ``LIBEWALD_BUILD_C_API_CUDA_FLOAT64`` option to select another precision.
   Multipole order zero returns the potential; order one its gradient
   (the negative electric field), and higher orders its higher derivatives when
   compiled. Precision availability depends on the selected CPU and CUDA
   precision options.
   A kernel that provides spatial derivatives can be transformed with
   ``ew_kernel_spatial_derivative_bundle_create``. The requested order is
   selected at runtime from the derivative orders compiled into that kernel;
   unsupported orders return ``EW_UNSUPPORTED``. Cartesian kernels append a
   symmetric derivative axis, indexed with ``ew_spatial_derivative_channel``.
   Symmetric and tesseral kernels concatenate fully symmetric field tensors
   into one packed axis. For base field rank ``r``, pass the combined field
   and derivative index counts to ``ew_spatial_derivative_channel`` with maximum
   order ``r + derivative_order``, then subtract
   ``ew_spatial_derivative_channel_count(r - 1)``. Query the kernel's result
   shape to allocate outputs; see :doc:`kernels` for layout details.
   Pass ``EW_KERNEL_DEFAULT`` for the ordinary field, ``EW_KERNEL_STRAIN`` for
   its nine cell responses, or combine with ``EW_KERNEL_RAW_DERIVATIVE`` for
   unsigned multipole derivatives. Add ``EW_KERNEL_ELECTRIC_FIELD`` to negate
   potential derivatives during evaluation: order one returns E and order two
   its gradient. This flag requires derivative order >= 1 and is inherited by
   bundles and strain wrappers. These are runtime choices, with no additional
   kernel template instantiations. These factory flags require the current ABI
   version.
3. Pass the ordered kernel array to ``ew_plan_create`` with cutoffs, precision,
   and direct or PME parameters. Prepare a workspace with
   ``ew_workspace_create``.
4. Pair each output buffer with its context in an ``ew_output`` array. Call
   ``ew_evaluate`` with ``EW_COMPLETE`` or an individual contribution and
   ``EW_OVERWRITE`` or ``EW_ADD``.
5. Synchronize before consuming CUDA results or releasing resources. Destroy
   workspaces, plans, kernels, contexts, and executors with their corresponding
   destroy functions. Destroying a handle does not wait for outstanding work.

The plan retains the kernel implementations. A workspace retains its prepared
storage but belongs to exactly one preparation state. After
``ew_plan_update_cell``, update contexts and neighbors and create a new
workspace. Cutoffs, kernel parameters, precision, and field count remain fixed.

Buffers and validation
----------------------

``ew_tensor_view`` describes a borrowed buffer. Shape includes the particle
axis; **strides are bytes**, including the particle stride. Negative strides
are supported. The logical origin must be aligned for the scalar type. Metadata
arrays only need to survive the call; numerical storage must survive CUDA
completion. Output components must have distinct addresses, and outputs must
not overlap inputs or each other. These aliasing requirements are caller
preconditions.

Each descriptor explicitly identifies host or CUDA device memory. The API
checks the declarations against the executor and performs no implicit transfers.
The caller must describe actual pointer ownership correctly. Context objects
and descriptor metadata always live on the host. Contexts are needed only for
complete and zero-mode evaluation.

Real-space evaluation requires an explicit all-pairs or full directed
image-aware neighbor descriptor. Rows contain offsets and separate
source-index and translation-index buffers. Their signed byte strides are part
of the descriptor, so interleaved caller-owned buffers can be passed without a
copy. Entries include self images when periodic self images can contribute.
Custom lists use the same representation; no rebuild happens inside evaluation.
The built-in
``ew_neighbor_list_create/rebuild/needs_rebuild/get_view`` functions expose the
executor-specific image-aware Verlet implementation through the same row
representation.
Both rebuild and motion checks require an explicit executor. Borrowed rows are
invalidated by rebuilding or destroying the owner. Device indices are
not downloaded or validated element by element.

Successful repeated evaluations allocate no descriptor or numerical storage.
A workspace must not be used concurrently. Validation checks all output
bindings before submitting numerical work. A failure during computation can
leave partial results; errors do not roll back queued work. CUDA errors may be
reported at ``ew_executor_synchronize``.

Exceptions from host preparation and stage dispatch are translated to status
codes. Numerical kernel methods must not throw from parallel loops. Check the
return value and read ``ew_last_error()`` after failure; the error string is local to the calling
thread and remains valid until a subsequent error changes it.

Custom compiled kernels
-----------------------

Write an ordinary C++ kernel satisfying :doc:`kernels`, then export a C factory:

.. code-block:: cpp

   #include <libewald/c/export.hpp>

   extern "C" ew_status make_my_kernel(double alpha, ew_kernel** out) {
       return libewald::c_api::export_kernel<libewald::OpenMPExecutor>(
           out, "my-kernel.context.f64.v1",
           [=] { return MyKernel(alpha); });
   }

Export its context with ``libewald::c_api::export_context`` and the same schema
name. The factory lambda runs inside the exception boundary. For custom
updates, ``ew_context_data`` checks the schema name and object size before
returning the borrowed context pointer to the originating module. Context
schema names must distinguish precision, layout, and version.

The extension ABI in ``<libewald/c/kernel_abi.h>`` contains only C records,
opaque pointers, and function pointers. The helper generates callbacks for
preparation and **whole numerical stages**. Dispatch occurs once per requested
field/stage; particle-pair and Fourier-mode loops retain the concrete kernel
and contraction types. Memory is destroyed by callbacks in its originating
module. No C++ vtable, STL object, exception, or RTTI identity crosses the ABI.

Link C++ factory modules with both ``libewald::c_api`` and ``libewald::ewald``
so they receive the core compiler settings. For CUDA factories, use
``libewald::cuda`` instead of ``libewald::ewald``, compile with nvcc and select
``CudaExecutor``. Kernels must meet
the same device-callability requirements as direct C++ use. Keep the module
loaded until all kernel, plan, context, and workspace handles derived from it
have been destroyed. This is a compiled extension mechanism, not a way to run
arbitrary host C callbacks inside GPU kernels.

Sharing requires the same source shape and scalar precision, cell, cutoff,
interpolation, and positions. Output shapes and kernel types may differ. The
stage ABI fixes structure-factor and mesh layouts; custom exporters must honor
those conventions. ``export_kernel`` handles that automatically.
``ew_plan_options.transform`` selects ``EW_FFT_COMPLEX`` (zero/default) or
``EW_FFT_REAL``; ``differentiation`` selects ``EW_DIFFERENTIATION_SPECTRAL``
(zero/default) or ``EW_DIFFERENTIATION_MESH_WEIGHTS``. Geometry and retained
spectra carry both settings. Scatter/gather mesh sizes count logical spatial
values, excluding padding; mode-operation sizes count complex coefficients.
Real spatial rows have ``2*(grid[2]/2+1)`` scalars, and the spectral last extent
is ``grid[2]/2+1``.

The optional ``mesh_layout`` callback describes the component counts and source
and result differential maps. It fills caller-owned host signature buffers;
query their sizes first with NULL buffers and zero capacities. Kernels sharing
source assignment must report identical source signatures. ``export_kernel``
provides this callback automatically. Custom spectral-only exporters may leave
it NULL.

ABI version and descriptor size are checked when adopting an implementation. If the C++
kernel satisfies ``SpatialDerivativeProvider<Kernel, 1>``, ``export_kernel``
also advertises the generic spatial-derivative bundle operation. Callers can
then pass the returned kernel to ``ew_kernel_spatial_derivative_bundle_create``
without knowing its concrete type.

Global reciprocal strain reduction
----------------------------------

``ew_reciprocal_strain_create`` prepares a global Fourier-space contraction for
an ordinary field kernel. ``ew_reciprocal_strain_workspace_create`` allocates its
reusable reduction scratch. After a PME reciprocal evaluation, call
``ew_reciprocal_strain_evaluate`` with the source plan/workspace and target
plan/workspace. It overwrites a contiguous nine-scalar ``(3,3)`` tensor without
inverse FFTs or particle strain interpolation.

When target coefficients differ from sources, use
``ew_plan_assign_source_spectrum`` on a compatible target plan and independent
workspace. This performs only assignment and the forward FFT. The target plan's
source shape must match the ordinary kernel's result shape. The same workspace
can supply both spectra when those coefficients coincide. Both plans must use
the preparation's cell, grid and spline order; scalar precision and execution
placement must also match. Cell updates invalidate retained spectra.

The result is ``R[a,b] = sum_p,c weights[c] * target[p,c] *
d(field[p,c])/d(epsilon[a,b])``, with fixed fractional particle positions and
fixed Cartesian source/target components. ``weights`` is optional host metadata
with the kernel's result shape; NULL means unit weights. Include packed target
multiplicities and energy coefficients exactly once. Source multiplicities
remain part of the kernel. No half factor, minus sign, or transpose is applied.
For ``U = 0.5 * sum(target * field)`` and
``W[i,j] = -dU/d(epsilon[j,i])``, the reciprocal contribution is ``-0.5 * R.T``.
Real-space, self, boundary and application-specific deformation terms remain
the caller's responsibility. The existing local strain-field API is unchanged.

CUDA calls enqueue work on the executor stream. Keep all buffers and handles
alive until completion, and order spectrum production before consumption when
using different streams. Preparation weights are copied from host memory;
reduction output resides in executor memory. Recreate the reduction when its
cell, kernel, cutoff, or mesh changes.

The extension descriptor now includes an optional ``reciprocal_strain`` factory.
``export_kernel`` provides it for kernels satisfying ``StrainKernel``. Custom
exporters can leave it NULL, in which case creation returns ``EW_UNSUPPORTED``.
The current ABI also incorporates potential-relative multipole orders and their
scalar order-zero layout. ABI version 9 adds optional packed build positions to
``ew_neighbor_view`` so Verlet image indices stay valid across periodic wrapping.
It also adds transform/differentiation settings and differential mesh layout
metadata to the extension boundary.
Leave ``reference_positions`` NULL for externally supplied rows relative to the
current centered displacement; views returned by the built-in Verlet list fill
it automatically. **Rebuild C/Python extensions and clients against the matching
headers and library when upgrading to ABI version 9**.

The shared library SONAME tracks ``EW_ABI_VERSION``. ABI 9 also adds kernel
capability metadata. Old clients must be rebuilt; do not redirect an older
SONAME to the new library.

Use ``ew_kernel_get_capabilities`` before preparing a plan to inspect derivative
bundle and reciprocal-strain support, the minimum mesh-weight spline order
(zero means unsupported), and the maximum spline order accepted by the C API.
Custom exporters set ``mesh_weight_min_spline_order`` and provide ``mesh_layout``
when they support mesh-weight differentiation.

``ew_plan_update_cell_with_workspace`` refreshes a selected current workspace
while retaining its FFT storage. Other workspaces and borrowed spectra become
stale. Update boundary contexts and rebuild neighbor lists after a cell change.
