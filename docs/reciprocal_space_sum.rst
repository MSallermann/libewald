Reciprocal-space contribution
=============================

The nonzero reciprocal contribution is selected with
``EwaldStage::reciprocal_space`` on a ``PreparedPlan``. A direct plan
enumerates reciprocal lattice vectors. A PME plan obtains the same contribution
through source assignment, FFTs, the analytical reciprocal operator, and field
gathering. Multiple fields share structure factors in the direct path and the
source assignment and forward transform in the PME path.

This stage excludes real-space, self-correction, and zero-mode terms. The
default ``EwaldStage::complete`` combines all four contributions. Individual
stages are useful for validation and for applications that assemble a larger
calculation; ordinary applications should follow :doc:`workflow`.

The reciprocal term is the truncated nonzero-mode sum

.. math::

   y_i^{\mathrm{reciprocal}} = \frac{1}{V}
   \sum_{\mathbf k\ne0} e^{i\mathbf k\cdot\mathbf r_i}
   \widehat T(\mathbf k)\,S(\mathbf k).

The selected kernel supplies the operator and source contraction. The outer
evaluation interface remains the same for direct and particle-mesh execution.
