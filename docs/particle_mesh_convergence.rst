Particle-mesh parameter convergence
===================================

``estimate_particle_mesh_field_convergence`` evaluates three complete
particle-mesh Ewald fields and applies a geometric-tail estimate to their
successive differences. It works with multipole kernels, including the dipole
field kernel, and measures the field itself rather than only an energy.

The settings are supplied by the caller so that one source of error can be
isolated. To measure mesh and interpolation error, keep the Ewald cutoffs and
spline order fixed and increase the grid. To measure truncation error, keep a
mesh large enough for every reciprocal cutoff and increase the cutoffs. The
three settings must be ordered from coarse to fine.

For example, a dipole field mesh refinement can be evaluated as follows:

.. code-block:: cpp

   using Settings = libewald::ParticleMeshEwaldSettings<>;
   const std::array<Settings, 3> settings{
       Settings{cutoffs, {.x = 16, .y = 16, .z = 16}},
       Settings{cutoffs, {.x = 24, .y = 24, .z = 24}},
       Settings{cutoffs, {.x = 32, .y = 32, .z = 32}},
   };

   const auto estimate = libewald::estimate_particle_mesh_field_convergence(
       settings, cell, libewald::CartesianMultipoleKernel<1, 0>{alpha}, positions, dipoles,
       zero_mode_context, libewald::FftwBackend<>{});

   if (estimate.converged() && estimate.fine_error <= target_field_tolerance) {
       // The finest setting is suitable for this configuration and target.
   }

``fine_error`` is an empirical estimate of the remaining field error in the
finest evaluation, not a rigorous bound. A parameter search should therefore
include a safety factor and should validate the selected setting on a second
configuration. The real-space, reciprocal-space, mesh, spline-order, and
zero-mode contributions are all included in every field evaluation.

The repository also contains ``validation/estimate_particle_mesh_dipole.py``.
It applies the same three-level estimate to a dipole configuration, tests the
available spline orders and meshes, and writes a CSV/PNG pair with the selected
settings and a direct-Ewald diagnostic.
