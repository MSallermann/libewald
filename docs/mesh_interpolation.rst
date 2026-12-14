Mesh interpolation
==================

Particle assignment and result interpolation are independent of the FFT
implementation and the analytical Ewald kernel. The
``libewald::MeshInterpolation`` concept describes this part of the algorithm.
An interpolation policy provides two operations:

* ``for_each_point`` visits every mesh point coupled to one particle and gives
  its real-space weight.
* ``fourier_window`` gives the amplitude applied to one mesh frequency by one
  assignment or interpolation operation.

``libewald::scatter_to_mesh`` assigns every component of a tensor field to a
component-major mesh. ``libewald::gather_from_mesh`` performs the reverse
operation with the same weights. Both functions support strided tensor fields
and perform no allocation.

Trilinear interpolation
-----------------------

``libewald::TrilinearMeshInterpolation<>`` couples a particle to the two nearest
periodic grid points along every fractional cell axis, producing eight points
in three dimensions. The weights form a partition of unity, so source totals
are preserved by assignment.

The corresponding continuous cloud-in-cell Fourier window is

.. math::

   W(\mathbf n) = \prod_{a=1}^3
   \left[
     \frac{\sin(\pi n_a/N_a)}{\pi n_a/N_a}
   \right]^2.

The particle-mesh plan uses the same policy for assignment and interpolation,
so it applies :math:`1/W^2` to the reciprocal operator. This is a deconvolution
of the two interpolation steps. It corrects the smooth attenuation represented
by the continuous window, while finite-grid aliasing remains an approximation
error.

Cardinal B-spline interpolation
-------------------------------

``libewald::BSplineMeshInterpolation<Order>`` provides higher-order cardinal
B-spline assignment. ``Order`` is the number of coupled grid points per axis;
the spline degree is ``Order - 1``. The default order is four, so
``BSplineMeshInterpolation<>`` is cubic and visits 64 mesh points per particle
in three dimensions. ``CubicBSplineMeshInterpolation`` is a convenience alias
for the same policy.

The one-step Fourier window is

.. math::

   W(\mathbf n) = \prod_{a=1}^3
   \left[
     \frac{\sin(\pi n_a/N_a)}{\pi n_a/N_a}
   \right]^{\mathtt{Order}}.

The particle-mesh plan consequently applies :math:`1/W^2` for the combined
scatter and gather. As with trilinear interpolation, this corrects the
continuous assignment window but does not remove all aliases of the sampled
mesh. Order two is exactly trilinear interpolation. Increasing the order
suppresses aliases more strongly while increasing assignment and interpolation
work as :math:`\mathtt{Order}^3`.

Selecting a policy
------------------

The interpolation policy is supplied to the ``PreparedPlan`` PME constructor.
Select trilinear interpolation explicitly:

.. code-block:: cpp

   std::vector<libewald::FieldKernel<>> kernels{kernel};
   libewald::PreparedPlan plan(
       cell, parameters, kernels, libewald::FftwBackend<>{},
       libewald::TrilinearMeshInterpolation<>{}, executor);

A higher-order policy can replace it without changing the FFT adapter or
kernel. Its ``fourier_window`` must describe one application of its real-space
weights because the plan squares that window for scatter followed by gather.

For example, select cubic B-spline interpolation with:

.. code-block:: cpp

   std::vector<libewald::FieldKernel<>> kernels{kernel};
   libewald::PreparedPlan plan(
       cell, parameters, kernels, libewald::FftwBackend<>{},
       libewald::CubicBSplineMeshInterpolation<>{}, executor);

Optional SIMD interpolation
----------------------------

Link ``libewald::simd`` and include
``<libewald/ewald/mesh/simd/interpolation.hpp>`` to select Highway interpolation:

.. code-block:: cpp

   using Interpolation = libewald::SimdBSplineMeshInterpolation<4, double>;
   using Executor = libewald::OpenMPExecutor;
   std::vector<libewald::FieldKernel<double, Executor, Interpolation>> kernels{kernel};
   libewald::PreparedPlan plan(
       cell, parameters, kernels, libewald::FftwBackend<double>{},
       Interpolation{}, executor);

``SimdDynamicBSplineInterpolation<Real>`` selects spline orders 1–8 at runtime.
Both policies use ordinary scalar tensor fields and work with any interaction
kernel, including derivative bundles. Stencils are prepared once per particle
and reused across output components. Scatter and the Fourier window retain the
ordinary B-spline definitions.

The default ``MeshSimdAxis::stencil`` vectorizes neighboring mesh samples along
z. It keeps lanes independent through the x and y contractions, then performs
one horizontal reduction per vector block. Periodically wrapped samples use
their exact wrapped indices. The alternative ``MeshSimdAxis::particles`` uses
one particle per lane, gathers its mesh samples, and avoids horizontal
reductions. Select the axis as the third template argument of the fixed-order
policy, or the second argument of the runtime policy. Their relative speed
depends on precision, spline order, grid layout and workload; the supplied
benchmark compares both. SIMD changes floating-point summation order.

The shared host gather dispatch in ``gather_from_mesh`` and ``PreparedPlan``
recognizes ``BatchedMeshInterpolation<Interpolation, Positions, Mesh, Results>``.
A custom policy opts in by supplying:

.. code-block:: cpp

   std::size_t preferred_gather_batch_size() const noexcept;

   template<bool Add, class Positions, class Mesh, class Results>
   void gather_batch(const PeriodicCell<Real>& cell, GridShape shape,
                     const Positions& positions, const Mesh& mesh,
                     Results& results, std::size_t first,
                     std::size_t count) const;

The views describe the full fields. The method processes only
``[first, first + count)``, accepts zero counts and arbitrary tails, and writes
every logical result component. ``Add`` selects accumulation instead of
replacement. The batch size must be positive, and disjoint batches must be safe
to execute concurrently. The built-in SIMD policies allocate no heap storage
while gathering and accept strided particle fields. CUDA retains its existing
per-particle gather dispatch. Highway uses the compile target selected by the
consumer; this implementation does not add runtime ISA dispatch.
