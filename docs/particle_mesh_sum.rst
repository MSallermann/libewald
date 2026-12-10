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
