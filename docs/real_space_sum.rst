Real-space contribution
=======================

The real-space contribution is selected with
``EwaldStage::real_space`` on a ``PreparedPlan``. The same stage is used
by direct Ewald and PME. The complete stage includes it automatically.

The caller supplies either ``AllPairsNeighborList``, a built-in
``VerletNeighborList``, or a borrowed ``NeighborListView`` through
``EvaluationNeighbors``. Rows contain candidate source indices; the summation
still applies the periodic-image and cutoff tests. Neighbor lists are never
rebuilt implicitly.

For target ``i`` the contribution has the form

.. math::

   y_i^{\mathrm{real}} = \sum_j \sum_{\mathbf n}'
   T_{\mathrm{sr}}(\mathbf r_i-\mathbf r_j+A\mathbf n)s_j.

The prime excludes the central self interaction. Noncentral periodic images of
the same particle remain included. See :doc:`workflow` for the evaluation
lifecycle and :doc:`neighbor_list` for neighbor-list construction.
