Field convergence estimates
===========================

``estimate_field_convergence`` measures convergence using actual field
evaluations. It does not assume a particular analytical kernel or a particular
mesh implementation. The caller supplies three settings from coarse to fine
and a callback that evaluates the field for each setting::

   const std::array<Settings, 3> settings{{coarse, medium, fine}};

   const auto estimate = libewald::estimate_field_convergence(
       settings,
       [&](const Settings& current) {
           return evaluate_field(positions, sources, current);
       });

The default norm is the RMS component-wise difference over all target
particles. ``FieldMaximumDifference`` is available when a maximum component
error is more appropriate. The estimator reports the differences between the
three levels and extrapolates the remaining error of the finest field from the
observed geometric tail. A ratio below one is required for a finite estimate;
otherwise the sequence is reported as unconverged.

For direct Ewald, refine the real and reciprocal cutoffs while keeping the
positions and sources unchanged. For particle-mesh Ewald, measure cutoff
refinement and mesh refinement separately so that truncation and interpolation
errors are not mixed together. The result is an empirical estimate, not a
rigorous error bound.
